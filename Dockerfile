FROM python:3.10-slim
WORKDIR /app

# libgl1 / libglib2.0-0 are needed by OpenCV; (libgl1-mesa-glx no longer exists on current Debian)
RUN apt-get update -y && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV MEDIAPIPE_DISABLE_GPU=1 KMP_DUPLICATE_LIB_OK=True OMP_NUM_THREADS=4 \
    HOST=0.0.0.0 PORT=10000 PYTHONUNBUFFERED=1

COPY requirements.txt .
# CPU-only torch keeps the image small
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 10000
CMD ["python", "server.py"]
