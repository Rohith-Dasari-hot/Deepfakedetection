#!/usr/bin/env bash
# Runs once when the Codespace is created: installs system + Python dependencies.
set -e
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends libgl1 libglib2.0-0
python -m pip install --upgrade pip
# CPU-only PyTorch first (avoids a ~2 GB CUDA download), then everything else
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python check_setup.py || echo "check_setup reported issues (e.g. model weights) - see above"
echo "Ready. Start the app with:  python server.py"
