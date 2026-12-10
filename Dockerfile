FROM python:3.12-slim-bookworm AS cpu

ENV PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics YOLO_AUTOINSTALL=false

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.8.0+cpu torchvision==0.23.0+cpu

FROM cpu AS export

WORKDIR /model
RUN python -m pip install --no-cache-dir ultralytics==8.4.231 onnx==1.20.1 opencv-python==4.11.0.86
COPY IURS_YOLO11n_best.pt .
RUN python -c 'from ultralytics import YOLO; YOLO("IURS_YOLO11n_best.pt").export(format="onnx", imgsz=640, opset=17, simplify=False, dynamic=False, nms=False, device="cpu")'

FROM cpu AS runtime

WORKDIR /app
COPY requirements-api.txt .
RUN python -m pip install --no-cache-dir -r requirements-api.txt \
    && useradd --system --uid 10001 detector
COPY --from=export /model/IURS_YOLO11n_best.onnx .
COPY inference_api.py plate_tracking.py tracking_sessions.py plate_bytetrack.yaml tracking.html LICENSE .
USER detector

CMD ["sh", "-c", "exec python -m uvicorn inference_api:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
