# YOLO11n number plate detector

Run the included `IURS_YOLO11n_best.pt` checkpoint in a Streamlit app. The model detects license plates and returns bounding boxes and confidence scores.

## Run locally

Use Python 3.12. Clone the repository and run these commands from its root:

```sh
git clone https://github.com/Arnavvs/yolo-number-plate-detection.git
cd yolo-number-plate-detection
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://127.0.0.1:8501), leave **Demo clip** selected, and click **Run detection**. The built-in clip is a two-second synthetic example. You can also upload a video, connect a camera on the machine running the app, or use a video feed reachable from that machine.

**Download frames, video and boxes** exports `annotated.mp4`, one annotated JPEG per processed frame, and `detections.jsonl`. The JSON Lines file contains the frame index, nominal playback time, and each detection’s `[x_min, y_min, x_max, y_max]` coordinates in source-frame pixels and confidence score.

## Test from the command line

```sh
python detector.py samples/plate-demo.mp4 --output demo-results
```

The output directory must be new. CPU inference works with the included checkpoint.

## Streamlit Community Cloud

Use `main` as the branch, `app.py` as the entry point, and Python 3.12. The repository includes Python and Linux dependency files. The demo clip and video uploads work without access to a local camera.

## Model and license

The checkpoint was fine-tuned from Ultralytics YOLO11n on [IURS-NPDS v1](https://doi.org/10.17632/sxrnr7hwtk.1). This project is distributed under [AGPL-3.0](LICENSE). The [Ultralytics license information](https://www.ultralytics.com/license) describes its licensing options.
