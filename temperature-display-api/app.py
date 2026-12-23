import asyncio
from io import BytesIO

from fastapi import FastAPI, HTTPException, Request, Response
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from cropper import crop_png


MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 4_194_304
FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}

app = FastAPI(
    title="Temperature Display Crop API",
    description="Upload a camera image to return an 8× PNG crop of the display above the keypad.",
)
crop_slot = asyncio.Lock()


@app.get("/health")
def health():
    return {"status": "ok"}


def process_image(payload, expected_format):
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

    output = crop_png(frame)
    if output is None:
        raise HTTPException(422, "Temperature display not found.")
    return output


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

    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Image exceeds the 8 MiB upload limit.")
        payload.extend(chunk)
    if not payload:
        raise HTTPException(400, "Image body is empty.")

    if crop_slot.locked():
        raise HTTPException(429, "Cropper is busy. Try again shortly.", headers={"Retry-After": "2"})
    async with crop_slot:
        png = await run_in_threadpool(process_image, bytes(payload), expected_format)

    return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})
