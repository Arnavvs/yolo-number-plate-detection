"""Serve source-frame license plate boxes for a single JPEG or PNG."""

import asyncio
import os
import secrets
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from PIL import Image, JpegImagePlugin, PngImagePlugin
from starlette.concurrency import run_in_threadpool

from plate_tracking import TRACKING_FLOOR
from tracking_sessions import SESSION_TTL, TrackingSessions

MODEL = Path(__file__).resolve().with_name("IURS_YOLO11n_best.onnx")
IMAGE_SIZE = 640
MAX_BYTES = 4 * 1024 * 1024
MAX_PIXELS = 4_194_304
MAX_DETECTIONS = 300
NMS_IOU = 0.7
IMAGE_FORMATS = {"image/jpeg": JpegImagePlugin.JpegImageFile, "image/png": PngImagePlugin.PngImageFile}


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
    with TemporaryDirectory(prefix="yolo-tracking-") as directory:
        app.state.tracking = TrackingSessions(Path(directory))
        yield


app = FastAPI(
    title="YOLO11n License Plate Detection",
    description=(
        "Detect license plates in one image or track them across ordered frames. "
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


def decode_image(payload, decoder):
    # Ultralytics patches Image.open to fall back to HEIF. The API explicitly
    # accepts JPEG and PNG, so open with the matching Pillow decoder.
    try:
        with decoder(BytesIO(payload)) as source:
            width, height = source.size
            if width * height > MAX_PIXELS:
                raise HTTPException(413, "Image exceeds the 4,194,304-pixel limit.")
            return source.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image exceeds the pixel limit.") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(400, "Could not decode the supplied image.") from exc

def predict_image(model, image, confidence):
    width, height = image.size
    tensor, scale, left, top = letterbox(image)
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


def predict(model, payload, image_format, confidence):
    return predict_image(model, decode_image(payload, image_format), confidence)


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
IMAGE_BODY = {"requestBody": {"required": True, "content": {
    content_type: {"schema": {"type": "string", "format": "binary"}}
    for content_type in IMAGE_FORMATS
}}}


def require_key(request: Request, x_api_key: str | None = Depends(api_key_header)):
    if not secrets.compare_digest((x_api_key or "").encode(), request.app.state.api_key):
        raise HTTPException(401, "Missing or invalid API key.")


def image_format(request):
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type not in IMAGE_FORMATS:
        raise HTTPException(415, "Send a JPEG or PNG image.")
    return IMAGE_FORMATS[media_type]


async def read_image_body(request):
    image = bytearray()
    async for chunk in request.stream():
        if len(image) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Image exceeds the 4 MiB limit.")
        image.extend(chunk)
    return image


def inference_slot(request):
    slot = request.app.state.inference_slot
    if slot.locked():
        raise HTTPException(429, "Detector is busy.", headers={"Retry-After": "1"})
    return slot


@app.get("/", include_in_schema=False)
def tracking_player():
    return FileResponse(Path(__file__).with_name("tracking.html"), media_type="text/html",
                        headers={"Cache-Control": "no-store"})


@app.post("/v1/detect", openapi_extra=IMAGE_BODY, dependencies=[Depends(require_key)])
async def detect(request: Request, confidence: float = Query(default=0.25, gt=0, le=1)):
    fmt = image_format(request)
    async with inference_slot(request):
        image = await read_image_body(request)
        return await run_in_threadpool(
            predict, request.app.state.model, image, fmt, confidence
        )


class TrackingOptions(BaseModel):
    sample_fps: float = Field(default=8, ge=1, le=30)


def get_session(request, session_id):
    session = request.app.state.tracking.get(session_id)
    if session is None:
        raise HTTPException(404, "Tracking session expired or was not found.")
    if session.busy:
        raise HTTPException(409, "A frame is still processing for this session.")
    return session


@app.post("/v1/tracking/sessions", status_code=201, dependencies=[Depends(require_key)])
async def create_tracking_session(request: Request, options: TrackingOptions):
    async with inference_slot(request):
        # Import tracker dependencies without blocking unrelated requests. All
        # session map changes run on the event loop, outside the worker.
        await run_in_threadpool(load_tracker_dependencies)
        session_id = request.app.state.tracking.create(options.sample_fps)
    if session_id is None:
        raise HTTPException(429, "Tracking session limit reached. Delete an old session.")
    return {"session_id": session_id, "sample_fps": options.sample_fps,
            "expires_after_idle_seconds": SESSION_TTL}


def load_tracker_dependencies():
    from ultralytics.trackers.byte_tracker import BYTETracker

    return BYTETracker


def process_tracking_frame(model, session, payload, fmt, frame_index, seconds):
    image = decode_image(payload, fmt)
    detection = predict_image(model, image, TRACKING_FLOOR)
    return session.process(image, detection, frame_index, seconds)


@app.post("/v1/tracking/sessions/{session_id}/frames", openapi_extra=IMAGE_BODY,
          dependencies=[Depends(require_key)])
async def track_frame(request: Request, session_id: str, frame_index: int = Query(ge=0),
                      seconds: float | None = Query(default=None, ge=0, allow_inf_nan=False)):
    fmt = image_format(request)
    session = get_session(request, session_id)
    if session.finished:
        raise HTTPException(409, "Tracking session has ended.")
    if frame_index == session.last_frame:
        return session.last_result
    if frame_index != session.last_frame + 1:
        raise HTTPException(409, f"Expected frame_index {session.last_frame + 1}.")
    timestamp = frame_index / session.sample_fps if seconds is None else seconds
    if session.last_result is not None and timestamp < session.last_result["seconds"]:
        raise HTTPException(409, "Frame timestamps must be in order.")

    async with inference_slot(request):
        session.busy = True
        try:
            payload = await read_image_body(request)
            try:
                return await run_in_threadpool(
                    process_tracking_frame, request.app.state.model, session,
                    payload, fmt, frame_index, timestamp
                )
            except HTTPException:
                raise
            except Exception:
                session.finished = True  # the tracker may already have consumed this frame
                raise
        except OverflowError as exc:
            raise HTTPException(409, str(exc)) from exc
        finally:
            session.busy = False


@app.get("/v1/tracking/sessions/{session_id}", dependencies=[Depends(require_key)])
async def tracking_summary(request: Request, session_id: str):
    session = get_session(request, session_id)
    return {"unique_tracks": len(session.book), "finished": session.finished,
            "tracks": session.book.summary()}


@app.post("/v1/tracking/sessions/{session_id}/finish", dependencies=[Depends(require_key)])
async def finish_tracking_session(request: Request, session_id: str):
    session = get_session(request, session_id)
    session.finished = True
    return {"unique_tracks": len(session.book), "finished": True, "tracks": session.book.summary()}


@app.get("/v1/tracking/sessions/{session_id}/crops/{track_id}", dependencies=[Depends(require_key)])
async def best_crop(request: Request, session_id: str, track_id: int):
    session = get_session(request, session_id)
    track = session.book.tracks.get(track_id)
    if track is None:
        raise HTTPException(404, "No crop is available for this track.")
    return Response((session.book.directory / track.best["filename"]).read_bytes(),
                    media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.delete("/v1/tracking/sessions/{session_id}", status_code=204,
            dependencies=[Depends(require_key)])
async def delete_tracking_session(request: Request, session_id: str):
    get_session(request, session_id)
    request.app.state.tracking.remove(session_id)
    return Response(status_code=204)
