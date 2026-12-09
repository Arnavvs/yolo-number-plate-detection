"""Run the IURS YOLO detector on a file, camera index, or network video feed."""

import argparse
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import imageio_ffmpeg
from ultralytics import YOLO

WEIGHTS = Path(__file__).resolve().with_name('IURS_YOLO11n_best.pt')
FEED_SCHEMES = {'rtsp', 'rtsps', 'rtmp', 'rtmps', 'http', 'https'}


def video_source(value):
    value = str(value)
    return int(value) if value.isdecimal() else value


def detect_video(source, weights, output, *, confidence=0.25, max_frames=None, preview=None):
    source = video_source(source)
    network = isinstance(source, str) and urlsplit(source).scheme.lower() in FEED_SCHEMES
    if (network or isinstance(source, int)) and max_frames is None:
        raise ValueError('Set a frame limit for live feeds.')
    if max_frames is not None and max_frames < 1:
        raise ValueError('Frame limit must be at least 1.')

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    frames = output / 'frames'
    frames.mkdir()
    model = YOLO(str(weights))
    if network:
        capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000,
        ])
    else:
        capture = cv2.VideoCapture(source)

    encoder = None
    frame_count = detection_count = 0
    try:
        if not capture.isOpened():
            raise RuntimeError('Could not open the video source.')
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0

        with (output / 'detections.jsonl').open('w', encoding='utf-8') as log:
            while max_frames is None or frame_count < max_frames:
                success, frame = capture.read()
                if not success:
                    break
                result = model.predict(frame, imgsz=640, conf=confidence, verbose=False)[0]
                annotated = result.plot()
                filename = f'frame_{frame_count:06d}.jpg'
                success, jpeg = cv2.imencode('.jpg', annotated)
                if not success:
                    raise RuntimeError('Could not encode an annotated frame.')
                (frames / filename).write_bytes(jpeg.tobytes())

                if encoder is None:
                    height, width = annotated.shape[:2]
                    encoder = imageio_ffmpeg.write_frames(
                        str(output / 'annotated.mp4'), (width, height), fps=fps,
                        pix_fmt_in='bgr24', codec='libx264', macro_block_size=1,
                        output_params=['-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-movflags', '+faststart'],
                    )
                    encoder.send(None)
                encoder.send(annotated.tobytes())

                boxes = []
                for x1, y1, x2, y2, score, class_id in result.boxes.data.cpu().tolist():
                    boxes.append({'xyxy': [x1, y1, x2, y2], 'confidence': score,
                                  'class_id': int(class_id), 'class_name': result.names[int(class_id)]})
                log.write(json.dumps({'frame': frame_count, 'image': f'frames/{filename}',
                                      'seconds': frame_count / fps, 'boxes': boxes}) + '\n')
                frame_count += 1
                detection_count += len(boxes)
                if preview is not None:
                    preview(annotated, frame_count, detection_count)
    finally:
        capture.release()
        if encoder is not None:
            encoder.close()

    if frame_count == 0:
        raise RuntimeError('The source did not return any frames.')
    if not (output / 'annotated.mp4').stat().st_size:
        raise RuntimeError('Could not produce the annotated video.')
    return frame_count, detection_count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='Video path, camera index, or HTTP/RTSP/RTMP feed')
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--confidence', type=float, default=0.25)
    parser.add_argument('--max-frames', type=int)
    args = parser.parse_args()
    frames, detections = detect_video(args.source, args.weights, args.output,
                                      confidence=args.confidence, max_frames=args.max_frames)
    print(f'Wrote {frames} frames with {detections} detections to {args.output}')
