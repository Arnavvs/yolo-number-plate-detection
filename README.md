# YOLO11n number plate detector

Run the included `IURS_YOLO11n_best.pt` checkpoint in a Streamlit app. The model detects plates and tracks their IDs across consecutive frames with ByteTrack.

## Run locally

Use Python 3.12. Clone the repository and run these commands from the tracking branch:

```sh
git clone https://github.com/Arnavvs/yolo-number-plate-detection.git
cd yolo-number-plate-detection
git checkout yolo-inference-api
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://127.0.0.1:8501), leave **Demo clip** selected, and click **Run detection**. The built-in clip is a two-second synthetic example. You can also upload a video, connect a camera on the machine running the app, or use a video feed reachable from that machine.

Tracking samples 8 frames per second by default. You can change the rate,
limit the number of frames, or uncheck **Track plates across frames** for the
original per-frame detection mode. A zero frame limit runs until the source
ends or stops supplying frames.

**Download frames, video and boxes** exports `annotated.mp4`, annotated
JPEGs, and `detections.jsonl` with source-frame pixel coordinates,
confidence, and track ID where available. Tracking runs also export
`best_plates/plate_<id>.jpg` and `best_plates/tracks.json`.
Each plate crop comes from the original sampled frame, without the overlay.
Selection uses detection confidence (50%), normalized Laplacian sharpness
(35%), and source crop size (15%). The four most recent candidate crops are
kept during processing. The export retains one JPEG per track. Large crops
are fitted within 768 × 384 without upscaling.

The unique track count is per stream. A detection can keep its ID after a
short miss, within ByteTrack’s configured 15-processed-frame buffer.
Long occlusion, re-entry and difficult crossings may produce a new ID or
an ID switch. The application does not read plate characters.

## Test from the command line

```sh
python detector.py samples/plate-demo.mp4 --sample-fps 8 --output demo-results
```

The output directory must be new. CPU inference works with the included
checkpoint. Pass `--detect-only` for the original per-frame CLI.
Run the regression tests with `python -m unittest discover -s tests`.

## Streamlit Community Cloud

Use `yolo-inference-api` as the branch, `app.py` as the entry point, and Python 3.12 for the tracking UI. The repository includes Python and Linux dependency files. The demo clip and video uploads work without access to a local camera.

## Detection API

Deploy the Docker service using the included Render Blueprint. It uses the free
web service plan and generates a `YOLO_API_KEY` secret. A manually configured
Docker web service can use the same Dockerfile with `/health` as its health
check and `YOLO_API_KEY` set in the service environment. The build exports
the included checkpoint to ONNX. The running service uses ONNX Runtime on CPU.

Send a JPEG or PNG as the raw body of `POST /v1/detect`. The gateway can send a
decoded frame from the JT/T 1078 stream and attach its own frame timestamp to
the result. Set `YOLO_API_URL` to the deployed base URL and `YOLO_API_KEY` to
the service secret in your shell before testing.

```sh
curl --fail-with-body -X POST "${YOLO_API_URL}/v1/detect" \
  -H "X-API-Key: ${YOLO_API_KEY}" \
  -H 'Content-Type: image/jpeg' \
  --data-binary @frame.jpg
```

The response contains the original image `width` and `height` and a `boxes`
array. Each plate has an `xyxy` box in source-image pixels and a
`confidence` score. An image with no detections returns an empty array.
Use the optional `confidence` query parameter to change the default of 0.25.
The service accepts images up to 4 MiB and 4,194,304 pixels. When inference is
busy, it returns HTTP 429 so live callers can drop stale frames. The service
processes frames in memory and exposes its API schema at `/docs`.

## Hosted tracking

Open the Render service root for video upload or browser camera tracking.
Enter the existing `YOLO_API_KEY`. The browser submits sampled JPEGs and
shows the latest analyzed frame with boxes and IDs. Click a best-crop image to
download it. The original `POST /v1/detect` remains available for integrations
that need independent detections.

Send `X-API-Key` on every tracking request.

| Endpoint | Input or result |
| --- | --- |
| `POST /v1/tracking/sessions` | JSON `{"sample_fps":8}`. Returns a session ID. |
| `POST /v1/tracking/sessions/{id}/frames?frame_index=0` | Raw JPEG/PNG by the same rules as `/v1/detect`. Returns current boxes with `track_id`, unique-track count, and any updated best crops. |
| `POST /v1/tracking/sessions/{id}/finish` | Finalizes the session and returns the summary for all detected tracks. |
| `GET /v1/tracking/sessions/{id}` | Returns track observations and the metadata for each best crop. |
| `GET /v1/tracking/sessions/{id}/crops/{track_id}` | Returns JPEG bytes suitable for a downstream API. |
| `DELETE /v1/tracking/sessions/{id}` | Releases the session and temporary crops. |

Send ordered frames with a zero-based, consecutive `frame_index`. Optional
`seconds` supplies the source timestamp. A retry of the most recently
accepted frame index returns the cached result. For a `429`, retry the
same index. A separate ByteTrack instance persists for each session.
The tracker sees low-confidence boxes and empty frames so it can reconnect
short misses. No OCR or NE2.0 request is performed.

Render uses the same service setup, health route, key, and Docker entry point.
This API runs explicitly as one worker with one inference in flight. It
retains up to three sessions and 500 tracks per session, with 20-minute idle
expiry. Session state and JPEGs in temporary storage are lost when the
service restarts or spins down. Download crops before relying on retention.
Sampling is a target. The free instance can process fewer frames per
second than requested, especially for a live source.

To roll out the change on the existing service, merge into
`yolo-inference-api` and trigger **Manual Deploy → Deploy latest commit**.
No new secret is required.

## Model and license

The checkpoint was fine-tuned from Ultralytics YOLO11n on [IURS-NPDS v1](https://doi.org/10.17632/sxrnr7hwtk.1). This project is distributed under [AGPL-3.0](LICENSE). The [Ultralytics license information](https://www.ultralytics.com/license) describes its licensing options.
