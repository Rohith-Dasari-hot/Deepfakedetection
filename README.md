# DeepFake Detection - Video Classifier

Flask web app that classifies an uploaded video as **REAL** or **FAKE** using a ResNeXt50 + LSTM model.
Pipeline: face detection (MediaPipe) -> first 20 face frames -> ResNeXt50 features -> LSTM -> verdict + confidence.

## Run it in VS Code (Windows / macOS / Linux)

1. Install **Python 3.10 or 3.11** (not 3.12+, MediaPipe does not support it) and VS Code with the *Python* extension.
2. `File > Open Folder...` and choose this `deepfakedetection` folder.
3. Open a terminal (`Ctrl+` ` ) and create a virtual environment:
   ```bash
   # Windows (PowerShell)
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   python3.11 -m venv .venv && source .venv/bin/activate
   ```
   Then `Ctrl+Shift+P` -> **Python: Select Interpreter** -> pick `.venv`.
4. Install dependencies: `pip install -r requirements.txt`
   (Linux only, optional: install CPU PyTorch first to avoid a 2 GB download:
   `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`)
5. Check everything: `python check_setup.py`
6. Start the app: `python server.py`, or press **F5** and choose *DeepFake Detection: run server*.
7. Open http://127.0.0.1:5000, sign up, go to **Detect**, upload an MP4/AVI/MOV.

The **first account you create becomes the admin** (it sees the Admin page for dataset uploads).

### Model weights
On first run the weights (`df_model.pt`) are downloaded from Hugging Face (`imtiyaz123/DF_Model`) and cached.
If you are offline, or the repo is private/removed, put your own file at `model/df_model.pt` - it takes priority.
Until weights are available the app still starts; the Detect page shows a clear message.

### Configuration (optional)
Copy `.env.example` to `.env`. Useful keys: `PORT`, `FLASK_DEBUG`, `MAX_VIDEO_MB`, `SECRET_KEY`,
`RESULT_TTL_MINUTES`, `HF_MODEL_REPO`. Never set `FLASK_DEBUG=1` on a public server.

### Test
`python tests/smoke_test.py` - runs ~28 checks (auth, CSRF, admin rules, upload validation, full detection
pipeline). Without real weights it uses a random network, so it verifies plumbing, **not accuracy**.

## Run on GitHub (no local install)
1. Push this repo to GitHub, then **Code -> Codespaces -> Create codespace on main**.
2. Wait for setup to finish (it runs `.devcontainer/setup.sh`: installs system libs and all dependencies).
3. In the terminal: `python server.py` - open the forwarded port 5000 when prompted.
4. Every push runs the smoke test automatically (GitHub Actions, `.github/workflows/tests.yml`).
5. To update: edit files, then `git add . && git commit -m "message" && git push`.

## Project layout
```
server.py          Flask app: routes, auth, model loading, video -> verdict pipeline
models.py          User table (SQLAlchemy)
templates/         Jinja pages (home, login, signup, detect, admin, privacy, terms)
static/            CSS
check_setup.py     Environment checker
tests/             Smoke test
.vscode/           Launch configs and tasks (F5 / Run Task)
instance/          Created at runtime: users.db, secret_key, temporary results (git-ignored)
legacy/            Old React build, static admin demo, evaluation notebook (not used at runtime)
Dockerfile, render.yaml   Deployment (Render needs more than the free 512 MB tier)
```

## Notes
- Results (face crops and graph) are only visible to logged-in users and are deleted after `RESULT_TTL_MINUTES`.
- Uploaded videos are deleted right after analysis.
- Confidence is the model's softmax probability for the predicted class. Reported accuracy figures for the
  model have not been verified by anything in this repository - evaluate on a labelled test set before quoting one.
