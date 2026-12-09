"""Serve source-frame license plate boxes for a single JPEG or PNG."""

import asyncio
import os
import secrets
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Header, HTTPException, Query, Request
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

MODEL = Path(__file__).resolve().with_name("IURS_YOLO11n_best.onnx")
IMAGE_SIZE = 640
MAX_BYTES = 4 * 1024 * 1024
MAX_PIXELS = 4_194_304
MAX_DETECTIONS = 300
NMS_IOU = 0.7
IMAGE_FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    key = os.environ.get("YOLO_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set YOLO_API_KEY before starting the service.")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
    app.state.api_key = key.encode()
    app.state.model = model
    app.state.inference_slot = asyncio.Semaphore(1)
    yield


app = FastAPI(
    title="YOLO11n License Plate Detection",
    description=(
        "Detect license plates in one image. "
        "[AGPL-3.0 source code](https://github.com/Arnavvs/yolo-number-plate-detection/tree/yolo-inference-api)."
    ),
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


def letterbox(image):
    width, height = image.size
    scale = min(IMAGE_SIZE / width, IMAGE_SIZE / height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    left = (IMAGE_SIZE - size[0]) // 2
    top = (IMAGE_SIZE - size[1]) // 2
    padded = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (114, 114, 114))
    padded.paste(image.resize(size, Image.Resampling.BILINEAR), (left, top))
    tensor = np.asarray(padded, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray(tensor), scale, left, top


def suppress_overlaps(boxes, scores):
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size and len(keep) < MAX_DETECTIONS:
        current = order[0]
        keep.append(current)
        candidates = order[1:]
        start = np.maximum(boxes[current, :2], boxes[candidates, :2])
        end = np.minimum(boxes[current, 2:], boxes[candidates, 2:])
        intersection = np.maximum(0, end - start).prod(axis=1)
        union = areas[current] + areas[candidates] - intersection
        order = candidates[intersection <= NMS_IOU * union]
    return keep


def predict(model, payload, image_format, confidence):
    try:
        with Image.open(BytesIO(payload), formats=[image_format]) as source:
            width, height = source.size
            if width * height > MAX_PIXELS:
                raise HTTPException(413, "Image exceeds the 4,194,304-pixel limit.")
            tensor, scale, left, top = letterbox(source.convert("RGB"))
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image exceeds the pixel limit.") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(400, "Could not decode the supplied image.") from exc

    output = model.run(None, {model.get_inputs()[0].name: tensor})[0]
    predictions = output[0].T
    selected = predictions[predictions[:, 4] >= confidence]
    centers = selected[:, :2]
    half_sizes = selected[:, 2:4] / 2
    boxes = np.concatenate((centers - half_sizes, centers + half_sizes), axis=1)
    scores = selected[:, 4]
    keep = suppress_overlaps(boxes, scores)
    boxes = (boxes[keep] - [left, top, left, top]) / scale
    boxes = np.clip(boxes, 0, [width, height, width, height])
    detections = [
        {
            "xyxy": box.tolist(),
            "confidence": float(scores[index]),
            "class_id": 0,
            "class_name": "license_plate",
        }
        for index, box in zip(keep, boxes)
        if box[2] > box[0] and box[3] > box[1]
    ]
    return {"width": width, "height": height, "boxes": detections}


@app.post("/v1/detect", openapi_extra={
    "requestBody": {
        "required": True,
        "content": {
            content_type: {"schema": {"type": "string", "format": "binary"}}
            for content_type in IMAGE_FORMATS
        },
    },
})
async def detect(
    request: Request,
    x_api_key: str = Header(default=""),
    confidence: float = Query(default=0.25, gt=0, le=1),
):
    if not secrets.compare_digest(x_api_key.encode(), request.app.state.api_key):
        raise HTTPException(401, "Missing or invalid API key.")

    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type not in IMAGE_FORMATS:
        raise HTTPException(415, "Send a JPEG or PNG image.")

    slot = request.app.state.inference_slot
    if slot.locked():
        raise HTTPException(429, "Detector is busy.", headers={"Retry-After": "1"})

    async with slot:
        image = bytearray()
        async for chunk in request.stream():
            if len(image) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "Image exceeds the 4 MiB limit.")
            image.extend(chunk)
        return await run_in_threadpool(
            predict, request.app.state.model, image, IMAGE_FORMATS[media_type], confidence
        )
