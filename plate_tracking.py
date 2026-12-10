"""Bounded per-track crop histories shared by the video CLI and HTTP API."""

import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

TRACKER_CONFIG = Path(__file__).resolve().with_name("plate_bytetrack.yaml")
TRACKING_FLOOR = 0.05


@dataclass
class PlateTrack:
    observations: int = 0
    best: dict | None = None
    recent: deque = field(default_factory=lambda: deque(maxlen=4))


class CropBook:
    def __init__(self, directory, *, max_tracks=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_tracks = max_tracks
        self.tracks = {}

    def __len__(self):
        return len(self.tracks)

    def record(self, image, detections, frame_index, seconds):
        changed = []
        for box in detections:
            track_id = box.get("track_id")
            if track_id is None:
                continue
            x1, y1, x2, y2 = box["xyxy"]
            crop = image.crop((
                max(0, math.floor(x1)), max(0, math.floor(y1)),
                min(image.width, math.ceil(x2)), min(image.height, math.ceil(y2)),
            ))
            if min(crop.size) < 3:
                continue
            if track_id not in self.tracks:
                if self.max_tracks is not None and len(self) >= self.max_tracks:
                    raise OverflowError("Tracking session reached its vehicle limit.")
                self.tracks[track_id] = PlateTrack()
            track = self.tracks[track_id]

            confidence = box["confidence"]
            source_width, source_height = crop.size
            crop.thumbnail((768, 384), Image.Resampling.LANCZOS)
            gray = np.asarray(crop.convert("L"), dtype=np.float32)
            laplacian = (
                gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] +
                gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]
            )
            sharpness = float(laplacian.var()) if laplacian.size else 0.0
            pixel_area = source_width * source_height
            quality = (
                0.50 * confidence + 0.35 * min(1, math.log1p(sharpness) / math.log1p(1600)) +
                0.15 * min(1, math.sqrt(pixel_area / 8192))
            )
            best_path = self.directory / f"plate_{track_id:06d}.jpg"
            candidate = {
                "frame_index": frame_index, "seconds": seconds, "confidence": confidence,
                "sharpness": sharpness, "pixel_area": pixel_area, "quality": quality,
                "source_width": source_width, "source_height": source_height,
            }
            slot = track.observations % track.recent.maxlen
            recent_path = self.directory / f".plate_{track_id:06d}_{slot}.jpg"
            crop.save(recent_path, quality=95)
            track.observations += 1
            track.recent.append({**candidate, "path": recent_path})
            if track.best is None or quality > track.best["quality"]:
                next_best = best_path.with_suffix(".tmp")
                next_best.write_bytes(recent_path.read_bytes())
                next_best.replace(best_path)
                track.best = {**candidate, "filename": best_path.name}
                changed.append(track_id)
        return changed

    def summary(self, track_ids=None):
        return [
            {"track_id": track_id, "observations": self.tracks[track_id].observations,
             "best": self.tracks[track_id].best}
            for track_id in (self.tracks if track_ids is None else track_ids)
        ]

    def export(self):
        manifest = self.directory / "tracks.json"
        manifest.write_text(json.dumps([
            {**entry, "recent_observations": [
                {k: value for k, value in observation.items() if k != "path"}
                for observation in self.tracks[entry["track_id"]].recent
            ]}
            for entry in self.summary()
        ], indent=2), encoding="utf-8")
        for candidate in self.directory.glob(".plate_*.jpg"):
            candidate.unlink()
        return manifest
