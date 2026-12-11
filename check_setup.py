"""Quick environment check. Run:  python check_setup.py"""
import importlib
import importlib.metadata as md
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
ok = True


def line(status, msg):
    print(f"[{status}] {msg}")


v = sys.version_info
if (3, 9) <= v[:2] <= (3, 11):
    line("OK", f"Python {v.major}.{v.minor}.{v.micro}")
else:
    ok = False
    line("FAIL", f"Python {v.major}.{v.minor} - use 3.10 or 3.11 (mediapipe does not support newer versions)")

for mod, hint in [("flask", "Flask"), ("flask_login", "Flask-Login"), ("flask_sqlalchemy", "Flask-SQLAlchemy"),
                  ("dotenv", "python-dotenv"), ("numpy", "numpy"), ("cv2", "mediapipe (installs opencv)"),
                  ("matplotlib", "matplotlib"), ("torch", "torch"), ("torchvision", "torchvision"),
                  ("huggingface_hub", "huggingface-hub")]:
    try:
        importlib.import_module(mod)
        try:
            ver = md.version({"flask_login": "Flask-Login", "flask_sqlalchemy": "Flask-SQLAlchemy",
                              "dotenv": "python-dotenv", "cv2": "opencv-contrib-python",
                              "huggingface_hub": "huggingface-hub"}.get(mod, mod))
        except Exception:
            ver = ""
        line("OK", f"{mod} {ver}".strip())
    except Exception as exc:
        ok = False
        line("FAIL", f"{mod} not importable ({exc.__class__.__name__}) -> pip install -r requirements.txt  [{hint}]")

try:
    import mediapipe as mp
    if hasattr(mp, "solutions"):
        line("OK", f"mediapipe {mp.__version__} (face mesh available)")
    else:
        line("WARN", "mediapipe has no 'solutions' API; app will use the OpenCV Haar fallback "
                     "(pip install \"mediapipe>=0.10.9,<=0.10.21\" to fix)")
except Exception as exc:
    line("WARN", f"mediapipe not importable ({exc}); app will use the OpenCV Haar fallback")

weights = BASE / "model" / "df_model.pt"
if weights.exists():
    line("OK", f"local weights found: {weights} ({weights.stat().st_size / 1e6:.0f} MB)")
else:
    line("INFO", "no local model/df_model.pt - weights will be downloaded from Hugging Face on first run")
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download("imtiyaz123/DF_Model", "df_model.pt")
        line("OK", f"Hugging Face download works, cached at {p}")
    except Exception as exc:
        ok = False
        line("FAIL", f"cannot download weights ({exc.__class__.__name__}: {exc}). "
                     "Get df_model.pt manually and place it in the 'model' folder.")

print("\nAll good - run: python server.py" if ok else "\nFix the FAIL items above, then re-run.")
sys.exit(0 if ok else 1)
