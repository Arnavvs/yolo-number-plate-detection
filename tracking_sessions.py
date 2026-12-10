"""Ordered tracking sessions for a single-worker deployment."""

from time import monotonic
from uuid import uuid4

import numpy as np

from plate_tracking import CropBook, TRACKER_CONFIG

SESSION_TTL = 1200
MAX_SESSIONS = 3
MAX_TRACKS_PER_SESSION = 500


class TrackingSession:
    def __init__(self, directory, sample_fps):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace, YAML

        self.tracker = BYTETracker(IterableSimpleNamespace(**YAML.load(TRACKER_CONFIG)))
        self.book = CropBook(directory, max_tracks=MAX_TRACKS_PER_SESSION)
        self.sample_fps = sample_fps
        self.last_used = monotonic()
        self.last_frame = -1
        self.last_result = None
        self.finished = False
        self.busy = False

    def process(self, image, detection, frame_index, seconds):
        from ultralytics.engine.results import Boxes

        width, height = image.size
        candidates = detection["boxes"]
        data = np.asarray([
            [*box["xyxy"], box["confidence"], box["class_id"]] for box in candidates
        ], dtype=np.float32).reshape(-1, 6)
        # Update the same tracker for the entire session, including empty frames.
        # Use the saved detection index for the crop rather than the Kalman box.
        tracks = self.tracker.update(Boxes(data, (height, width)))
        boxes = [{**candidates[int(row[-1])], "track_id": int(row[4])} for row in tracks]
        changed = self.book.record(image, boxes, frame_index, seconds)
        self.last_frame = frame_index
        self.last_result = {
            "frame_index": frame_index, "seconds": seconds,
            "width": width, "height": height, "boxes": boxes,
            "unique_tracks": len(self.book), "updated_best": self.book.summary(changed),
        }
        return self.last_result


class TrackingSessions:
    def __init__(self, directory):
        self.directory = directory
        self.sessions = {}

    def prune(self):
        now = monotonic()
        expired = [
            session_id for session_id, session in self.sessions.items()
            if not session.busy and now - session.last_used >= SESSION_TTL
        ]
        for session_id in expired:
            self.remove(session_id)

    def create(self, sample_fps):
        self.prune()
        if len(self.sessions) >= MAX_SESSIONS:
            return None
        session_id = uuid4().hex
        session = TrackingSession(self.directory / session_id, sample_fps)
        self.sessions[session_id] = session
        return session_id

    def get(self, session_id):
        self.prune()
        session = self.sessions.get(session_id)
        if session is not None:
            session.last_used = monotonic()
        return session

    def remove(self, session_id):
        from shutil import rmtree

        session = self.sessions.pop(session_id)
        rmtree(session.book.directory)
