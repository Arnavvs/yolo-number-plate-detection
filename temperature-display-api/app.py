import asyncio
from base64 import b64decode
from binascii import Error as Base64Error
from io import BytesIO
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from cropper import crop_png, display_crop, display_quality, encode_crop_png


MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 4_194_304
MAX_BATCH_BYTES = 12 * 1024 * 1024
FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}

app = FastAPI(
    title="Temperature Display Crop API",
    description="Upload a camera image to return an 8× PNG crop of the display above the keypad.",
)
crop_slot = asyncio.Lock()


@app.get("/health")
def health():
    return {"status": "ok"}


def decode_image(payload, expected_format):
    try:
        with Image.open(BytesIO(payload), formats=[expected_format]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Image exceeds the 4,194,304-pixel limit.")
            frame = ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError as error:
        raise HTTPException(413, "Image exceeds the pixel limit.") from error
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(400, "Could not decode the image.") from error

    if frame.width < 320 or frame.height < 240:
        raise HTTPException(422, "Image must be at least 320 × 240 pixels.")

    return frame


def process_image(payload, expected_format):
    output = crop_png(decode_image(payload, expected_format))
    if output is None:
        raise HTTPException(422, "Temperature display not found.")
    return output


async def read_payload(request, limit):
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > limit:
            raise HTTPException(413, "Request exceeds the upload limit.")
        payload.extend(chunk)
    if not payload:
        raise HTTPException(400, "Image body is empty.")
    return bytes(payload)


@app.post(
    "/v1/crop",
    response_class=Response,
    responses={
        200: {"description": "The 8× temperature display crop.", "content": {"image/png": {"schema": {"type": "string", "format": "binary"}}}},
        400: {"description": "Empty or invalid image."},
        413: {"description": "Image exceeds the upload or pixel limit."},
        415: {"description": "Unsupported image media type."},
        422: {"description": "Image is too small or no temperature display was found."},
        429: {"description": "Cropper is processing another request."},
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {kind: {"schema": {"type": "string", "format": "binary"}} for kind in FORMATS},
        }
    },
)
async def crop(request: Request):
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    expected_format = FORMATS.get(media_type)
    if expected_format is None:
        raise HTTPException(415, "Send image/jpeg, image/png, or image/webp.")

    payload = await read_payload(request, MAX_BYTES)
    if crop_slot.locked():
        raise HTTPException(429, "Cropper is busy. Try again shortly.", headers={"Retry-After": "2"})
    async with crop_slot:
        png = await run_in_threadpool(process_image, bytes(payload), expected_format)

    return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})


class FrameUpload(BaseModel):
    content_type: Literal["image/jpeg", "image/png", "image/webp"]
    data: str


class FrameBatch(BaseModel):
    frames: list[FrameUpload] = Field(min_length=2, max_length=5)


def choose_best_crop(batch):
    best = None
    for index, candidate in enumerate(batch.frames):
        try:
            payload = b64decode(candidate.data, validate=True)
        except (Base64Error, ValueError) as error:
            raise HTTPException(400, f"Frame {index} is not valid base64.") from error
        if len(payload) > MAX_BYTES:
            raise HTTPException(413, f"Frame {index} exceeds the 8 MiB upload limit.")

        frame = decode_image(payload, FORMATS[candidate.content_type])
        # Locate at reduced width for the batch. Rank the crops at source resolution.
        display = display_crop(frame, max_match_width=1280)
        if display is None:
            continue
        score = display_quality(display)
        if score is not None and (best is None or score > best[0]):
            best = score, index, frame, display

    if best is None:
        raise HTTPException(422, "No clear temperature display found in these frames.")

    _, index, frame, preview_crop = best
    # Refine the selected frame at full resolution using the single-image cropper.
    final_crop = display_crop(frame)
    if final_crop is None or display_quality(final_crop) is None:
        final_crop = preview_crop
    return index, encode_crop_png(final_crop)


@app.post(
    "/v1/crop/best",
    response_class=Response,
    responses={
        200: {
            "description": "8× PNG crop from the clearest candidate.",
            "content": {"image/png": {"schema": {"type": "string", "format": "binary"}}},
            "headers": {"X-Selected-Frame-Index": {"schema": {"type": "integer"}}},
        },
        400: {"description": "Invalid image or frame data."},
        413: {"description": "Request or image exceeds the upload limit."},
        415: {"description": "Unsupported request media type."},
        422: {"description": "Invalid batch or no clear temperature display found."},
        429: {"description": "Cropper is processing another request."},
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": {
                "type": "object",
                "required": ["frames"],
                "properties": {"frames": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 5,
                    "items": FrameUpload.model_json_schema(),
                }},
            }}},
        }
    },
)
async def crop_best(request: Request):
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(415, "Send a JSON batch of 2–5 still images.")
    payload = await read_payload(request, MAX_BATCH_BYTES)
    try:
        batch = FrameBatch.model_validate_json(payload)
    except ValidationError as error:
        raise HTTPException(422, "Send 2–5 frames with a supported content_type and base64 data.") from error

    if crop_slot.locked():
        raise HTTPException(429, "Cropper is busy. Try again shortly.", headers={"Retry-After": "2"})
    async with crop_slot:
        index, png = await run_in_threadpool(choose_best_crop, batch)

    return Response(
        png,
        media_type="image/png",
        headers={"Cache-Control": "no-store", "X-Selected-Frame-Index": str(index)},
    )
