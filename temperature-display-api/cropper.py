from base64 import b64decode
from io import BytesIO
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


DISPLAY_BOX = (103, 82, 230, 174)
UPSCALE_FACTOR = 8
cv2.setNumThreads(1)
def load_reference():
    encoded = os.environ.get("CONTROLLER_REFERENCE_B64")
    path = os.environ.get("CONTROLLER_REFERENCE_FILE")
    if encoded:
        source = BytesIO(b64decode(encoded, validate=True))
    elif path:
        source = Path(path)
    else:
        raise RuntimeError("Configure the controller reference before starting the API.")
    with Image.open(source) as image:
        if image.size != (303, 336):
            raise ValueError("The controller reference must be 303 × 336 pixels.")
        return image.convert("RGB")


REFERENCE = load_reference()


def find_display(original, reference, display_box, min_score=0.75):
    """Match keypad and housing edges while ignoring the screen and its glow."""
    frame = cv2.cvtColor(np.asarray(original.convert('RGB')), cv2.COLOR_RGB2GRAY)
    # Geometry of the supplied 303 × 336 controller reference.
    left_ref, top_ref, right_ref, bottom_ref = 34, 19, 299, 334
    panel = reference.crop((left_ref, top_ref, right_ref, bottom_ref))
    template = cv2.cvtColor(np.asarray(panel.convert('RGB')), cv2.COLOR_RGB2GRAY)
    mask = np.full_like(template, 255)
    mask[57-top_ref:191-top_ref, 78-left_ref:255-left_ref] = 0

    def edges(gray):
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.GaussianBlur(np.minimum(cv2.magnitude(x, y), 110.0), (3, 3), 0)

    def match_at_size(search, width, height):
        patch = cv2.resize(template, (width, height), interpolation=cv2.INTER_AREA)
        mask_small = cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA)
        valid = np.where(mask_small == 255, 255, 0).astype(np.uint8)
        scores = cv2.matchTemplate(search, edges(patch), cv2.TM_CCORR_NORMED, mask=valid)
        scores[~np.isfinite(scores) | (scores > 1.001)] = -1.0
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        return score, x, y

    # The controller is near the upper center in these fixed-camera views.
    fh, fw = frame.shape
    roi_x, roi_y = int(fw * 0.40), int(fh * 0.04)
    roi = frame[roi_y:int(fh * 0.65), roi_x:int(fw * 0.65)]
    half = cv2.resize(roi, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    search = edges(half)
    ratio = template.shape[0] / template.shape[1]
    best = None
    for width in range(max(14, round(fw*0.031)), min(search.shape[1], round(fw*0.078)), 3):
        for stretch in (0.9, 1.0, 1.1, 1.2):
            height = round(width * ratio * stretch)
            if height > search.shape[0]:
                continue
            score, x, y = match_at_size(search, width, height)
            if best is None or score > best[0]:
                best = score, roi_x+x*2, roi_y+y*2, width*2, height*2
    if best is None:
        return None, 0.0

    _, left, top, width, height = best
    x0, y0 = max(0, left-12), max(0, top-12)
    search = edges(frame[y0:top+height+18, x0:left+width+18])
    best = None
    for w in range(max(1, width-6), width+7):
        for h in range(max(1, height-9), height+10):
            if h > search.shape[0] or w > search.shape[1]:
                continue
            score, x, y = match_at_size(search, w, h)
            if best is None or score > best[0]:
                best = score, x0+x, y0+y, w, h
    if best is None or best[0] < min_score:
        return None, 0.0 if best is None else best[0]

    score, left, top, width, height = best
    x1, y1, x2, y2 = display_box
    sx, sy = width / template.shape[1], height / template.shape[0]
    box = (round(left + (x1-left_ref)*sx), round(top + (y1-top_ref)*sy),
           round(left + (x2-left_ref)*sx), round(top + (y2-top_ref)*sy))
    screen_mid_y = (box[1] + box[3]) / (2 * fh)
    if not 0.18 <= screen_mid_y <= 0.47 or width < 0.07 * fw:
        return None, score
    return box, score


def display_crop(image, *, max_match_width=None):
    match_image = image
    if max_match_width and image.width > max_match_width:
        height = round(image.height * max_match_width / image.width)
        if height >= 240:
            match_image = image.resize((max_match_width, height), Image.Resampling.LANCZOS)

    box, _ = find_display(match_image, REFERENCE, DISPLAY_BOX)
    if box is None:
        return None
    if match_image is not image:
        sx = image.width / match_image.width
        sy = image.height / match_image.height
        x1, y1, x2, y2 = box
        box = (round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy))
    return image.crop(box)


def display_quality(display):
    # Score the digit area at source resolution and exclude the bezel.
    gray = np.asarray(display.convert("L"))
    height, width = gray.shape
    digits = gray[round(height * 0.13):round(height * 0.57),
                  round(width * 0.10):round(width * 0.95)]
    if digits.size == 0:
        return None

    clipped = np.mean((digits <= 12) | (digits >= 244))
    low, high = np.percentile(digits, [7, 93])
    contrast = high - low
    smooth = cv2.GaussianBlur(digits, (3, 3), 0.55)
    sharpness = np.percentile(np.abs(cv2.Laplacian(smooth, cv2.CV_32F)), 90)
    if clipped >= 0.45 or contrast < 16 or sharpness < 4:
        return None
    return float(contrast * np.sqrt(sharpness) * (1 - clipped))


def encode_crop_png(display):
    size = (display.width * UPSCALE_FACTOR, display.height * UPSCALE_FACTOR)
    upscaled = display.resize(size, Image.Resampling.LANCZOS)
    output = BytesIO()
    upscaled.save(output, format="PNG", compress_level=3)
    return output.getvalue()


def crop_png(image):
    display = display_crop(image)
    return None if display is None else encode_crop_png(display)
