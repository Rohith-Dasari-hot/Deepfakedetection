"""DeepFake Detection - DeepFake video detection web app (Flask + ResNeXt50/LSTM).

Run locally:   python server.py        ->  http://127.0.0.1:5000
Check setup:   python check_setup.py
"""
import os

# Must be set before torch / mediapipe are imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import datetime
import logging
import re
import secrets
import shutil
import threading
import time
import uuid
import warnings
import zipfile
from functools import wraps
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # headless backend, must be selected before pyplot/Figure use
from matplotlib.figure import Figure  # noqa: E402

import numpy as np
import torch
import torch.nn as nn
from dotenv import load_dotenv
from flask import (Flask, abort, jsonify, redirect, render_template, request,
                   send_from_directory, session, url_for)
from flask_login import (LoginManager, current_user, login_required,
                         login_user, logout_user)
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from torchvision import models as tv_models
from torchvision import transforms
from werkzeug.utils import secure_filename

from models import User, db

try:  # MediaPipe is optional: we fall back to OpenCV's Haar cascade if it is unusable.
    import mediapipe as mp

    if not hasattr(mp, "solutions"):
        raise ImportError("this mediapipe build has no `solutions` API")
    MEDIAPIPE_OK = True
except Exception as _mp_err:  # pragma: no cover - depends on the local install
    mp = None
    MEDIAPIPE_OK = False
    _MP_ERROR = str(_mp_err)

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("deepfakedetection")
if not MEDIAPIPE_OK:
    logger.warning("MediaPipe unavailable (%s); using OpenCV Haar cascade for faces.", _MP_ERROR)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
INSTANCE_DIR = BASE_DIR / "instance"
UPLOAD_FOLDER = BASE_DIR / "Uploaded_Files"
RESULTS_FOLDER = INSTANCE_DIR / "results"          # per-analysis frames + graphs (login-protected)
FRAMES_FOLDER = RESULTS_FOLDER / "frames"
GRAPHS_FOLDER = RESULTS_FOLDER / "graphs"
DATASET_FOLDER = BASE_DIR / "datasets"
LOCAL_WEIGHTS = BASE_DIR / "model" / "df_model.pt"

for _d in (INSTANCE_DIR, UPLOAD_FOLDER, FRAMES_FOLDER, GRAPHS_FOLDER, DATASET_FOLDER, LOCAL_WEIGHTS.parent):
    _d.mkdir(parents=True, exist_ok=True)

HF_REPO = os.getenv("HF_MODEL_REPO", "imtiyaz123/DF_Model")
HF_FILE = os.getenv("HF_MODEL_FILE", "df_model.pt")
MAX_VIDEO_MB = int(os.getenv("MAX_VIDEO_MB", "100"))
MAX_DATASET_MB = int(os.getenv("MAX_DATASET_MB", "500"))
RESULT_TTL_SECONDS = int(os.getenv("RESULT_TTL_MINUTES", "60")) * 60
ALLOWED_VIDEO_EXT = {".mp4", ".avi", ".mov"}

SEQUENCE_LENGTH = 20      # frames fed to the LSTM
DISPLAY_FRAMES = 8        # face crops shown on the results page
MIN_FACE_FRAMES = 5       # refuse to classify with fewer usable face frames
MAX_FRAMES_SCANNED = 300  # give up looking for faces after this many frames
IM_SIZE = 112
LABELS = {0: "FAKE", 1: "REAL"}  # class order the published weights were trained with


def _load_secret_key() -> str:
    """SECRET_KEY from the environment, else a random key persisted in instance/."""
    key = os.getenv("SECRET_KEY")
    if key:
        return key
    key_file = INSTANCE_DIR / "secret_key"
    if key_file.exists():
        return key_file.read_text().strip()
    key = secrets.token_hex(32)
    key_file.write_text(key)
    logger.info("Generated a new SECRET_KEY at %s", key_file)
    return key


app = Flask(__name__, template_folder="templates", static_folder="static")
app.config.update(
    SECRET_KEY=_load_secret_key(),
    SQLALCHEMY_DATABASE_URI=os.getenv("DATABASE_URL", f"sqlite:///{(INSTANCE_DIR / 'users.db').as_posix()}"),
    SQLALCHEMY_TRACK_MODIFICATIONS=False,
    MAX_CONTENT_LENGTH=max(MAX_VIDEO_MB, MAX_DATASET_MB) * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("SESSION_COOKIE_SECURE", "0") == "1",
)

login_manager = LoginManager(app)
login_manager.login_view = "login"
db.init_app(app)


@login_manager.user_loader
def load_user(user_id):
    try:
        return db.session.get(User, int(user_id))
    except (TypeError, ValueError):
        return None


def init_db() -> None:
    """Create tables and add columns introduced after older databases were made."""
    with app.app_context():
        db.create_all()
        insp = inspect(db.engine)
        cols = {c["name"] for c in insp.get_columns("user")}
        if "is_admin" not in cols:
            with db.engine.begin() as conn:
                conn.execute(text('ALTER TABLE "user" ADD COLUMN is_admin BOOLEAN NOT NULL DEFAULT 0'))
            first = User.query.order_by(User.id).first()
            if first:  # old DB had no admin concept: promote the earliest account
                first.is_admin = True
                db.session.commit()
            logger.info("Migrated user table: added is_admin column")


init_db()

# --------------------------------------------------------------------------- #
# Security helpers: CSRF, admin guard, login throttling, headers
# --------------------------------------------------------------------------- #
def csrf_token() -> str:
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_hex(16)
    return session["_csrf"]


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def csrf_protect():
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token") or ""
        expected = session.get("_csrf", "")
        if not expected or not secrets.compare_digest(sent.encode(), expected.encode()):
            abort(400, description="Invalid or missing CSRF token. Reload the page and try again.")


@app.after_request
def security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    resp.headers.setdefault("Referrer-Policy", "same-origin")
    return resp


def admin_required(view):
    @wraps(view)
    @login_required
    def wrapper(*args, **kwargs):
        if not current_user.is_admin:
            abort(403)
        return view(*args, **kwargs)
    return wrapper


_attempts: dict = {}
_attempts_lock = threading.Lock()


def too_many_attempts(key: str, limit: int = 8, window: int = 300) -> bool:
    """Tiny in-memory throttle for login attempts (per IP)."""
    now = time.time()
    with _attempts_lock:
        hits = [t for t in _attempts.get(key, []) if now - t < window]
        hits.append(now)
        _attempts[key] = hits
        return len(hits) > limit


def safe_next(target):
    """Only allow same-site relative redirects after login."""
    if target and target.startswith("/") and not target.startswith("//") and "\\" not in target:
        return target
    return None


USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,20}$")
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")

# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class ModelUnavailable(RuntimeError):
    """The classifier weights could not be found or loaded."""


class VideoError(ValueError):
    """The uploaded video cannot be analysed (message is safe to show to the user)."""


class Model(nn.Module):
    """ResNeXt50 feature extractor + LSTM classifier (same layout as the trained weights)."""

    def __init__(self, num_classes=2, latent_dim=2048, lstm_layers=1, hidden_dim=2048, lstm_bias=False):
        super().__init__()
        backbone = tv_models.resnext50_32x4d(weights=None)  # weights come from df_model.pt
        self.model = nn.Sequential(*list(backbone.children())[:-2])
        # NOTE: the original training code passed `bidirectional` positionally, which
        # silently set bias=False. The published weights have no LSTM biases, so
        # lstm_bias=False is the default; load_model() retries with True if needed.
        self.lstm = nn.LSTM(latent_dim, hidden_dim, lstm_layers, bias=lstm_bias)
        self.relu = nn.LeakyReLU()
        self.dp = nn.Dropout(0.4)
        self.linear1 = nn.Linear(2048, num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        batch_size, seq_length, c, h, w = x.shape
        x = x.view(batch_size * seq_length, c, h, w)
        fmap = self.model(x)
        x = self.avgpool(fmap)
        x = x.view(batch_size, seq_length, 2048)
        x_lstm, _ = self.lstm(x, None)
        return fmap, self.dp(self.linear1(x_lstm[:, -1, :]))


def _resolve_weights() -> Path:
    """Local model/df_model.pt wins; otherwise download from Hugging Face (cached)."""
    if LOCAL_WEIGHTS.exists():
        return LOCAL_WEIGHTS
    try:
        from huggingface_hub import hf_hub_download

        logger.info("Downloading weights %s/%s from Hugging Face (first run only)...", HF_REPO, HF_FILE)
        return Path(hf_hub_download(repo_id=HF_REPO, filename=HF_FILE))
    except Exception as exc:
        raise ModelUnavailable(
            "Model weights not found. Either put df_model.pt in the 'model' folder, or connect "
            f"to the internet so it can be downloaded from Hugging Face ({HF_REPO}). Details: {exc}"
        ) from exc


def load_model(weights_path: Path = None) -> nn.Module:
    path = Path(weights_path) if weights_path else _resolve_weights()
    try:
        state = torch.load(path, map_location="cpu")
    except Exception as exc:
        raise ModelUnavailable(f"Could not read weights file {path}: {exc}") from exc
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ModelUnavailable("Unsupported checkpoint format (expected a state_dict).")
    state = {k.removeprefix("module."): v for k, v in state.items()}

    last_err = None
    for lstm_bias in (False, True):
        model = Model(2, lstm_bias=lstm_bias)
        try:
            model.load_state_dict(state, strict=True)
            model.eval()
            logger.info("Model loaded from %s (lstm_bias=%s)", path, lstm_bias)
            return model
        except RuntimeError as exc:
            last_err = exc
    raise ModelUnavailable(f"Weights do not match the network architecture: {last_err}")


class ModelManager:
    """Loads the model once and shares it between requests."""

    def __init__(self):
        self._model = None
        self._lock = threading.Lock()
        self.error = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def get(self) -> nn.Module:
        with self._lock:
            if self._model is None:
                try:
                    self._model = load_model()
                    self.error = None
                except ModelUnavailable as exc:
                    self.error = str(exc)
                    raise
            return self._model


model_manager = ModelManager()
_inference_slot = threading.Semaphore(1)  # one analysis at a time keeps RAM predictable

_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IM_SIZE, IM_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# --------------------------------------------------------------------------- #
# Video -> face crops
# --------------------------------------------------------------------------- #
class FaceCropper:
    """Returns a padded face crop from a BGR frame (MediaPipe Face Mesh, Haar fallback)."""

    PAD = 0.2

    def __init__(self):
        self._mesh = None
        self._cascade = None
        if MEDIAPIPE_OK:
            try:
                self._mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True, max_num_faces=1,
                    refine_landmarks=False, min_detection_confidence=0.5)
            except Exception as exc:  # pragma: no cover
                logger.warning("FaceMesh init failed (%s); using Haar cascade", exc)
        if self._mesh is None:
            self._cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._mesh is not None:
            self._mesh.close()

    def _box(self, frame):
        h, w = frame.shape[:2]
        if self._mesh is not None:
            res = self._mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if not res.multi_face_landmarks:
                return None
            pts = res.multi_face_landmarks[0].landmark
            xs, ys = [p.x for p in pts], [p.y for p in pts]
            x0, y0 = min(xs) * w, min(ys) * h
            return x0, y0, (max(xs) - min(xs)) * w, (max(ys) - min(ys)) * h
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        if len(faces) == 0:
            return None
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        return float(x), float(y), float(fw), float(fh)

    def crop(self, frame):
        box = self._box(frame)
        if box is None:
            return None
        h, w = frame.shape[:2]
        x, y, fw, fh = box
        px, py = fw * self.PAD, fh * self.PAD
        left, top = max(0, int(x - px)), max(0, int(y - py))
        right, bottom = min(w, int(x + fw + px)), min(h, int(y + fh + py))
        if right - left < 20 or bottom - top < 20:
            return None
        return frame[top:bottom, left:right]


def read_face_crops(video_path: Path):
    """First SEQUENCE_LENGTH frames that contain a usable face, as BGR crops."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoError("The video file could not be opened. Try re-encoding it as MP4 (H.264).")
    crops, scanned = [], 0
    try:
        with FaceCropper() as cropper:
            while len(crops) < SEQUENCE_LENGTH and scanned < MAX_FRAMES_SCANNED:
                ok, frame = cap.read()
                if not ok:
                    break
                scanned += 1
                crop = cropper.crop(frame)
                if crop is not None:
                    crops.append(crop)
    finally:
        cap.release()
    if scanned == 0:
        raise VideoError("The video appears to be empty or unreadable.")
    if len(crops) < MIN_FACE_FRAMES:
        raise VideoError(
            f"Only {len(crops)} frame(s) with a clearly visible face were found in the first "
            f"{scanned} frames (need at least {MIN_FACE_FRAMES}). Use a video with a visible, "
            "front-facing face.")
    return crops


def classify(crops) -> dict:
    """Run the network on face crops; returns label and class probabilities."""
    # The published weights were trained on frames passed to the transform in OpenCV's
    # BGR order (no RGB conversion), so we deliberately do the same here.
    batch = torch.stack([_transform(c) for c in crops]).unsqueeze(0)  # (1, T, 3, H, W)
    model = model_manager.get()
    with _inference_slot, torch.inference_mode():
        _, logits = model(batch)
        probs = torch.softmax(logits, dim=1)[0]
    pred = int(torch.argmax(probs).item())
    return {
        "label": LABELS[pred],
        "confidence": float(probs[pred].item() * 100),
        "p_fake": float(probs[0].item() * 100),
        "p_real": float(probs[1].item() * 100),
    }

# --------------------------------------------------------------------------- #
# Output files (frames / graph) and cleanup
# --------------------------------------------------------------------------- #
def save_display_frames(crops, job_id: str):
    idx = np.unique(np.linspace(0, len(crops) - 1, min(DISPLAY_FRAMES, len(crops))).round().astype(int))
    names = []
    for n, i in enumerate(idx):
        name = f"{job_id}_{n}.jpg"
        cv2.imwrite(str(FRAMES_FOLDER / name), crops[i])
        names.append(name)
    return names


def save_confidence_graph(p_real: float, p_fake: float, job_id: str) -> str:
    fig = Figure(figsize=(6, 6))
    ax = fig.subplots()
    ax.pie([p_real, p_fake], labels=["Real", "Fake"], colors=["#2ecc71", "#e74c3c"],
           autopct="%1.1f%%", startangle=90, explode=(0.05, 0), shadow=True,
           textprops={"fontsize": 13, "color": "white", "weight": "bold"},
           wedgeprops={"edgecolor": "#2c3e50", "linewidth": 2})
    ax.set_title("Model Confidence", color="white", fontsize=16, fontweight="bold", pad=16)
    ax.axis("equal")
    name = f"confidence_{job_id}.png"
    fig.savefig(GRAPHS_FOLDER / name, dpi=150, bbox_inches="tight", transparent=True)
    return name


def cleanup_old_files() -> None:
    """Delete analysis frames/graphs and stray uploads older than the TTL."""
    cutoff = time.time() - RESULT_TTL_SECONDS
    for folder in (FRAMES_FOLDER, GRAPHS_FOLDER, UPLOAD_FOLDER):
        for f in folder.glob("*"):
            try:
                if f.is_file() and f.stat().st_mtime < cutoff:
                    f.unlink()
            except OSError:
                pass

# --------------------------------------------------------------------------- #
# Routes: pages and auth
# --------------------------------------------------------------------------- #
@app.route("/")
def homepage():
    return render_template("home.html")


@app.route("/privacy")
def privacy():
    return render_template("privacy.html")


@app.route("/terms")
def terms():
    return render_template("terms.html")


@app.route("/healthz")
def healthz():
    return jsonify(status="ok", model_loaded=model_manager.loaded,
                   model_error=model_manager.error, face_detector="mediapipe" if MEDIAPIPE_OK else "haar")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for("homepage"))
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm_password") or ""

        error = None
        if not USERNAME_RE.match(username):
            error = "Username must be 3-20 characters: letters, numbers or underscore."
        elif not EMAIL_RE.match(email) or len(email) > 120:
            error = "Please enter a valid email address."
        elif len(password) < 8:
            error = "Password must be at least 8 characters."
        elif password != confirm:
            error = "Passwords do not match"
        elif User.query.filter_by(email=email).first():
            error = "Email already exists"
        elif User.query.filter(db.func.lower(User.username) == username.lower()).first():
            error = "Username already exists"
        if error:
            return render_template("signup.html", error=error), 400

        user = User(username=username, email=email)
        user.set_password(password)
        user.is_admin = User.query.count() == 0  # the first account becomes the admin
        db.session.add(user)
        try:
            db.session.commit()
        except IntegrityError:
            db.session.rollback()
            return render_template("signup.html", error="Email or username already exists"), 400
        login_user(user)
        return redirect(url_for("homepage"))
    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("homepage"))
    if request.method == "POST":
        if too_many_attempts(request.remote_addr or "unknown"):
            return render_template("login.html", error="Too many attempts. Please wait a few minutes."), 429
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user)
            return redirect(safe_next(request.args.get("next")) or url_for("homepage"))
        return render_template("login.html", error="Invalid email or password"), 401
    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("homepage"))

# --------------------------------------------------------------------------- #
# Routes: detection
# --------------------------------------------------------------------------- #
@app.route("/results/<kind>/<path:filename>")
@login_required
def results_file(kind, filename):
    folder = {"frames": FRAMES_FOLDER, "graphs": GRAPHS_FOLDER}.get(kind)
    if folder is None:
        abort(404)
    return send_from_directory(folder, filename)  # rejects path traversal


@app.route("/detect", methods=["GET", "POST"])
@login_required
def detect():
    if request.method == "GET":
        return render_template("detect.html", max_mb=MAX_VIDEO_MB)

    def fail(message, status=400):
        return render_template("detect.html", error=message, max_mb=MAX_VIDEO_MB), status

    video = request.files.get("video")
    if video is None:
        return fail("No video file uploaded")
    if not video.filename:
        return fail("No video file selected")
    ext = Path(secure_filename(video.filename)).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXT:
        return fail("Invalid file format. Please upload MP4, AVI, or MOV files.")
    if request.content_length and request.content_length > MAX_VIDEO_MB * 1024 * 1024:
        return fail(f"File size exceeds {MAX_VIDEO_MB}MB limit", 413)

    cleanup_old_files()
    job_id = uuid.uuid4().hex
    video_path = UPLOAD_FOLDER / f"{job_id}{ext}"  # never trust the client's file name
    video.save(video_path)
    try:
        started = time.time()
        crops = read_face_crops(video_path)
        result = classify(crops)
        frame_names = save_display_frames(crops, job_id)
        graph_name = save_confidence_graph(result["p_real"], result["p_fake"], job_id)
        elapsed = round(time.time() - started, 2)
        logger.info("Analysed video: %s (%.2f%%) in %.2fs", result["label"], result["confidence"], elapsed)
        data = {
            "output": result["label"],
            "confidence": round(result["confidence"], 2),
            "frames": frame_names,
            "frames_analyzed": len(crops),
            "processing_time": elapsed,
            "confidence_image": graph_name,
        }
        return render_template("detect.html", data=data, max_mb=MAX_VIDEO_MB)
    except VideoError as exc:
        return fail(str(exc))
    except ModelUnavailable as exc:
        logger.error("Model unavailable: %s", exc)
        return fail(str(exc), 503)
    except Exception:
        logger.exception("Unexpected error while processing video")
        return fail("Something went wrong while analysing the video. Check the server log for details.", 500)
    finally:
        video_path.unlink(missing_ok=True)

# --------------------------------------------------------------------------- #
# Routes: admin (dataset uploads)
# --------------------------------------------------------------------------- #
def get_datasets():
    items = []
    for f in sorted(DATASET_FOLDER.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True):
        st = f.stat()
        items.append({
            "name": f.name,
            "size": st.st_size,
            "upload_date": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        })
    return items


@app.route("/admin")
@admin_required
def admin():
    return render_template("admin.html", datasets=get_datasets())


@app.route("/admin/upload", methods=["POST"])
@admin_required
def admin_upload():
    dataset = request.files.get("dataset")
    if dataset is None:
        return jsonify(success=False, error="No file uploaded"), 400
    if not dataset.filename:
        return jsonify(success=False, error="No file selected"), 400
    filename = secure_filename(dataset.filename)
    if not filename.lower().endswith(".zip"):
        return jsonify(success=False, error="Invalid file format. Please upload ZIP files only."), 400

    tmp_path = DATASET_FOLDER / f".upload_{uuid.uuid4().hex}.tmp"
    try:
        dataset.save(tmp_path)
        if not zipfile.is_zipfile(tmp_path):
            raise ValueError("File is not a valid ZIP archive")
        with zipfile.ZipFile(tmp_path) as zf:
            bad = zf.testzip()
            if bad is not None:
                raise ValueError(f"ZIP is corrupt (bad member: {bad})")
        final_path = DATASET_FOLDER / filename
        if final_path.exists():
            final_path = DATASET_FOLDER / f"{final_path.stem}_{int(time.time())}.zip"
        shutil.move(str(tmp_path), final_path)
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        logger.warning("Dataset upload rejected: %s", exc)
        return jsonify(success=False, error=f"Error uploading dataset: {exc}"), 400

    logger.info("Dataset uploaded: %s", final_path.name)
    return jsonify(success=True, message="Dataset uploaded successfully", dataset={
        "name": final_path.name,
        "size": final_path.stat().st_size,
        "upload_date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

# --------------------------------------------------------------------------- #
# Error handlers
# --------------------------------------------------------------------------- #
def _wants_json() -> bool:
    return request.path.startswith("/admin/upload")


@app.errorhandler(400)
def bad_request(err):
    msg = getattr(err, "description", "Bad request")
    return (jsonify(success=False, error=msg), 400) if _wants_json() else (
        f"<h1>400 Bad Request</h1><p>{msg}</p><p><a href='/'>Home</a></p>", 400)


@app.errorhandler(403)
def forbidden(err):
    return (jsonify(success=False, error="Admin access required"), 403) if _wants_json() else (
        "<h1>403 Forbidden</h1><p>Admin access required.</p><p><a href='/'>Home</a></p>", 403)


@app.errorhandler(413)
def too_large(err):
    if _wants_json():
        return jsonify(success=False, error=f"File too large (max {MAX_DATASET_MB}MB)"), 413
    if request.path == "/detect":
        return render_template("detect.html", error=f"File size exceeds {MAX_VIDEO_MB}MB limit",
                               max_mb=MAX_VIDEO_MB), 413
    return "<h1>413 File too large</h1>", 413


def _warm_model() -> None:
    try:
        model_manager.get()
    except Exception as exc:
        logger.warning("Model preload failed (will retry on first detection): %s", exc)


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    if os.getenv("PRELOAD_MODEL", "1") == "1":
        threading.Thread(target=_warm_model, daemon=True).start()
    logger.info("DeepFake Detection running on http://%s:%s (debug=%s)", host, port, debug)
    # use_reloader=False keeps the VS Code debugger attached and avoids loading torch twice.
    app.run(host=host, port=port, debug=debug, use_reloader=False)
