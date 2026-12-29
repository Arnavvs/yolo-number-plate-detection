# Temperature Display Crop API

Send an image of the container controller as the raw body of `POST /v1/crop`. A successful response is the display-only PNG, resized 8× with Lanczos. The matcher uses keypad and housing edges and expects framing similar to the supplied camera views. It does not read the display.

```bash
curl --fail-with-body \
  -H 'Content-Type: image/jpeg' \
  --data-binary @frame.jpg \
  https://temperature-display-crop-api.onrender.com/v1/crop \
  -o temperature_display.png
```

Supported media types are `image/jpeg`, `image/png`, and `image/webp`. Uploads are limited to 8 MiB and 4,194,304 pixels. The API returns HTTP 422 if it cannot locate a display and HTTP 429 if the cropper is busy. Successful requests have no JSON wrapper. Error responses contain a JSON detail message.

Keep the 303 × 336 controller reference outside Git. Set `CONTROLLER_REFERENCE_FILE` to its local file path or set `CONTROLLER_REFERENCE_B64` as private deployment configuration. Run locally with `pip install -r requirements.txt` followed by `uvicorn app:app`. Use `GET /health` to check readiness and `GET /docs` for the API schema.

## Pick the clearest frame from playback

Send a single `POST /v1/crop/best` request with two to five sampled still images:

```json
{
  "frames": [
    {"content_type": "image/jpeg", "data": "<base64 JPEG from frame 1>"},
    {"content_type": "image/jpeg", "data": "<base64 JPEG from frame 2>"}
  ]
}
```

Sample frames roughly 500 ms apart while the controller is in view. The API locates the display in each image, rejects clipped or low-detail crops, and scores contrast and sharpness inside the digit area. It returns one 8× PNG and a zero-based `X-Selected-Frame-Index` response header. If no candidate passes, it returns HTTP 422. The batch limit is 12 MiB of JSON. Send one batch at a time.

`playback.js` exports `cropClearestDisplay(video, options)` for a playing HTML video element. Pass your app's same-origin backend proxy route as `endpoint` when the playback site is hosted separately. The proxy should forward the JSON body and return the PNG and selection header. The video source must allow canvas frame capture.
