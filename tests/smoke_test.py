"""End-to-end smoke test (no browser needed).  Run:  python tests/smoke_test.py

Covers auth, CSRF, admin protection, upload validation, and the full detection
pipeline. If model/df_model.pt is missing the test swaps in a RANDOMLY initialised
network, so it proves the pipeline works but its REAL/FAKE verdict is meaningless.

Optional: python tests/smoke_test.py path/to/face_image.jpg   (default: legacy/test.png)
"""
import io
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

_tmp = tempfile.mkdtemp(prefix="deepfakedetection_test_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_tmp, 'test.db').as_posix()}"
os.environ["SECRET_KEY"] = "test-secret"

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import server  # noqa: E402

PASSED, FAILED = [], []


def check(name, cond, extra=""):
    (PASSED if cond else FAILED).append(name)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra if not cond else ''}")


def make_video(path, frame_bgr, n=30, size=None):
    h, w = frame_bgr.shape[:2] if size is None else size[::-1]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
    for i in range(n):
        f = cv2.resize(frame_bgr, (w, h))
        vw.write(f)
    vw.release()


def new_client():
    c = server.app.test_client()
    with c.session_transaction() as s:
        s["_csrf"] = "tok"
    return c


def post(c, url, data=None, **kw):
    data = dict(data or {})
    data["csrf_token"] = "tok"
    return c.post(url, data=data, **kw)


def main():
    face_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "legacy" / "test.png"
    face = cv2.imread(str(face_path))

    if server.LOCAL_WEIGHTS.exists():
        print("Using real weights from model/df_model.pt")
    else:
        print("No local weights: using a RANDOM network to test the pipeline only")
        import torch
        torch.manual_seed(0)
        server.model_manager._model = server.Model(2).eval()

    before = {p for d in (server.FRAMES_FOLDER, server.GRAPHS_FOLDER) for p in d.glob("*")}

    anon = new_client()
    r = anon.get("/healthz")
    check("healthz ok", r.status_code == 200 and r.json["status"] == "ok")
    check("home page renders", anon.get("/").status_code == 200)
    check("signup page has CSRF field", b'name="csrf_token"' in anon.get("/signup").data)
    r = anon.get("/detect")
    check("/detect requires login", r.status_code == 302 and "/login" in r.headers["Location"])
    r = anon.post("/signup", data={"username": "x"})
    check("POST without CSRF is rejected", r.status_code == 400)

    # ---- accounts
    admin = new_client()
    r = post(admin, "/signup", {"username": "alice", "email": "Alice@Example.com",
                                "password": "password123", "confirm_password": "password123"})
    check("first signup succeeds + logs in", r.status_code == 302)
    user = new_client()
    r = post(user, "/signup", {"username": "bob", "email": "bob@example.com",
                               "password": "password123", "confirm_password": "password123"})
    check("second signup succeeds", r.status_code == 302)
    with server.app.app_context():
        flags = {u.username: u.is_admin for u in server.User.query.all()}
    check("first user is admin, second is not", flags == {"alice": True, "bob": False}, str(flags))

    r = post(new_client(), "/signup", {"username": "carol", "email": "bob@example.com",
                                       "password": "password123", "confirm_password": "password123"})
    check("duplicate email rejected", r.status_code == 400 and b"already exists" in r.data)
    r = post(new_client(), "/signup", {"username": "dave", "email": "dave@example.com",
                                       "password": "short", "confirm_password": "short"})
    check("short password rejected", r.status_code == 400)

    c = new_client()
    r = post(c, "/login", {"email": "alice@example.com", "password": "wrong"})
    check("bad password -> 401", r.status_code == 401)
    r = post(c, "/login?next=//evil.com", {"email": "alice@example.com", "password": "password123"})
    check("open redirect blocked", r.status_code == 302 and "evil.com" not in r.headers["Location"])

    # ---- admin protection
    check("non-admin gets 403 on /admin", user.get("/admin").status_code == 403)
    check("admin can open /admin", admin.get("/admin").status_code == 200)
    r = post(user, "/admin/upload", {"dataset": (io.BytesIO(b"x"), "d.zip")},
             content_type="multipart/form-data")
    check("non-admin cannot upload datasets", r.status_code == 403)
    r = post(admin, "/admin/upload", {"dataset": (io.BytesIO(b"not a zip"), "bad.zip")},
             content_type="multipart/form-data")
    check("invalid zip rejected", r.status_code == 400 and not r.json["success"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.txt", "hello")
    buf.seek(0)
    r = post(admin, "/admin/upload", {"dataset": (buf, "smoke_test_dataset.zip")},
             content_type="multipart/form-data")
    check("valid zip accepted", r.status_code == 200 and r.json["success"], str(r.data))
    if r.status_code == 200:
        (server.DATASET_FOLDER / r.json["dataset"]["name"]).unlink(missing_ok=True)

    # ---- detection
    def detect(c, path_or_bytes, name):
        data = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
        return post(c, "/detect", {"video": (io.BytesIO(data), name)}, content_type="multipart/form-data")

    r = detect(admin, b"hello", "notes.txt")
    check("bad extension shows an error in the page",
          r.status_code == 400 and b"Invalid file format" in r.data)

    novface = Path(_tmp, "noface.mp4")
    make_video(novface, np.full((240, 320, 3), 40, np.uint8))
    r = detect(admin, novface, "noface.mp4")
    check("video without a face -> friendly error", r.status_code == 400 and b"face" in r.data.lower())

    r = detect(admin, b"\x00" * 2000, "corrupt.mp4")
    check("corrupt video -> friendly error (no crash)", r.status_code == 400)

    if face is None:
        print("[SKIP] face image not found; skipping full pipeline test")
    else:
        good = Path(_tmp, "face.mp4")
        make_video(good, face, n=30, size=(480, 600))
        r = detect(admin, good, "face.mp4")
        ok = r.status_code == 200 and b"window.data" in r.data
        check("full pipeline returns results page", ok,
              re.sub(rb"\s+", b" ", r.data)[:300].decode(errors="ignore") if not ok else "")
        if ok:
            m = re.search(rb"window\.data = (\{.*?\});", r.data, re.S)
            import json
            d = json.loads(m.group(1))
            check("result has label + confidence in range",
                  d["output"] in ("REAL", "FAKE") and 0 <= d["confidence"] <= 100, str(d))
            check("frames were saved", len(d["frames"]) >= 5)
            fr = admin.get(f"/results/frames/{d['frames'][0]}")
            check("frame image is served to logged-in user", fr.status_code == 200 and fr.data[:2] == b"\xff\xd8")
            gr = admin.get(f"/results/graphs/{d['confidence_image']}")
            check("graph image is served", gr.status_code == 200 and gr.data[:4] == b"\x89PNG")
            check("results are private (anonymous blocked)",
                  anon.get(f"/results/frames/{d['frames'][0]}").status_code == 302)
            check("path traversal blocked", admin.get("/results/frames/..%2f..%2fsecret_key").status_code == 404)

    check("uploaded videos are deleted after analysis", not list(server.UPLOAD_FOLDER.glob("*")))

    # clean test artefacts
    for d in (server.FRAMES_FOLDER, server.GRAPHS_FOLDER):
        for p in d.glob("*"):
            if p not in before:
                p.unlink(missing_ok=True)

    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
