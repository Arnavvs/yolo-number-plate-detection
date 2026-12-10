"""Run the IURS YOLO detector on a file, camera index, or network video feed."""

import argparse
import json
import math
import time
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import imageio_ffmpeg
from PIL import Image
from ultralytics import YOLO

from plate_tracking import CropBook, TRACKER_CONFIG, TRACKING_FLOOR

WEIGHTS = Path(__file__).resolve().with_name('IURS_YOLO11n_best.pt')
FEED_SCHEMES = {'rtsp', 'rtsps', 'rtmp', 'rtmps', 'http', 'https'}


def video_source(value):
    value = str(value)
    return int(value) if value.isdecimal() else value


def open_video(source, network):
    if network:
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000,
        ])
    return cv2.VideoCapture(source)


def sample_frames(capture, source_fps, sample_fps, *, live=False):
    next_sample = 0.0
    started = time.monotonic()
    index = 0
    while True:
        success, frame = capture.read()
        if not success:
            return
        seconds = time.monotonic() - started if live else index / source_fps
        if sample_fps is None or seconds + 1e-9 >= next_sample:
            if sample_fps is not None:
                next_sample = (math.floor(seconds * sample_fps + 1e-9) + 1) / sample_fps
            yield index, seconds, frame
        index += 1


def frame_boxes(result, confidence, tracking):
    boxes = result.boxes
    ids = [None] * len(boxes) if boxes.id is None else [int(x) for x in boxes.id.cpu().tolist()]
    detections = []
    for xyxy, score, class_id, track_id in zip(
        boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.int().cpu().tolist(), ids,
    ):
        if track_id is None and score < confidence:
            continue
        item = {"xyxy": xyxy, "confidence": score, "class_id": class_id,
                "class_name": result.names[class_id]}
        if tracking:
            item["track_id"] = track_id
        detections.append(item)
    return detections


def annotate_tracks(frame, boxes):
    annotated = frame.copy()
    for box in boxes:
        x1, y1, x2, y2 = (round(value) for value in box["xyxy"])
        track_id = box["track_id"]
        label = f'ID {track_id}' if track_id is not None else 'Plate'
        label = f'{label} {box["confidence"]:.0%}'
        color = (90, 230, 70) if track_id is not None else (40, 190, 245)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
    return annotated


def detect_video(source, weights, output, *, confidence=0.25, max_frames=None, preview=None,
                 tracking=False, sample_fps=8.0, track_progress=None):
    source = video_source(source)
    network = isinstance(source, str) and urlsplit(source).scheme.lower() in FEED_SCHEMES
    live = network or isinstance(source, int)
    if max_frames is not None and max_frames < 1:
        raise ValueError('Frame limit must be at least 1.')
    if tracking and not 1 <= sample_fps <= 30:
        raise ValueError('Sampling rate must be between 1 and 30 FPS.')

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    frames = output / 'frames'
    frames.mkdir()
    model = YOLO(str(weights))
    book = CropBook(output / 'best_plates') if tracking else None
    capture = open_video(source, network)

    encoder = None
    frame_count = detection_count = 0
    try:
        if not capture.isOpened():
            raise RuntimeError('Could not open the video source.')
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0

        output_fps = min(fps, sample_fps) if tracking else fps
        sampled = sample_frames(capture, fps, output_fps if tracking else None, live=live)
        with (output / 'detections.jsonl').open('w', encoding='utf-8') as log:
            for source_frame, seconds, frame in sampled:
                if tracking:
                    result = model.track(frame, persist=True, tracker=str(TRACKER_CONFIG),
                                         imgsz=640, conf=TRACKING_FLOOR, verbose=False)[0]
                    boxes = frame_boxes(result, confidence, tracking=True)
                    changed = book.record(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                                          boxes, source_frame, seconds)
                    annotated = annotate_tracks(frame, boxes)
                else:
                    result = model.predict(frame, imgsz=640, conf=confidence, verbose=False)[0]
                    boxes = frame_boxes(result, confidence, tracking=False)
                    annotated = result.plot()
                filename = f'frame_{frame_count:06d}.jpg'
                success, jpeg = cv2.imencode('.jpg', annotated)
                if not success:
                    raise RuntimeError('Could not encode an annotated frame.')
                (frames / filename).write_bytes(jpeg.tobytes())

                if encoder is None:
                    height, width = annotated.shape[:2]
                    encoder = imageio_ffmpeg.write_frames(
                        str(output / 'annotated.mp4'), (width, height), fps=output_fps,
                        pix_fmt_in='bgr24', codec='libx264', macro_block_size=1,
                        output_params=['-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-movflags', '+faststart'],
                    )
                    encoder.send(None)
                encoder.send(annotated.tobytes())

                row = {'frame': frame_count, 'image': f'frames/{filename}',
                       'seconds': seconds if tracking else frame_count / fps, 'boxes': boxes}
                if tracking:
                    row['source_frame'] = source_frame
                log.write(json.dumps(row) + '\n')
                frame_count += 1
                detection_count += len(boxes)
                if preview is not None:
                    preview(annotated, frame_count, detection_count)
                if track_progress is not None and book is not None:
                    track_progress(book, changed)
                if max_frames is not None and frame_count >= max_frames:
                    break
    finally:
        capture.release()
        if encoder is not None:
            encoder.close()

    if frame_count == 0:
        raise RuntimeError('The source did not return any frames.')
    if not (output / 'annotated.mp4').stat().st_size:
        raise RuntimeError('Could not produce the annotated video.')
    if book is not None:
        book.export()
    return frame_count, detection_count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='Video path, camera index, or HTTP/RTSP/RTMP feed')
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--confidence', type=float, default=0.25)
    parser.add_argument('--max-frames', type=int, help='Stop after this many processed frames')
    parser.add_argument('--sample-fps', type=float, default=8)
    parser.add_argument('--detect-only', action='store_true', help='Run the original per-frame detector')
    args = parser.parse_args()
    frames, detections = detect_video(args.source, args.weights, args.output,
                                      confidence=args.confidence, max_frames=args.max_frames,
                                      tracking=not args.detect_only, sample_fps=args.sample_fps)
    print(f'Wrote {frames} frames with {detections} detections to {args.output}')
