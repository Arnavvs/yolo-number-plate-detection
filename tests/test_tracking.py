import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from tracking_sessions import TrackingSession


class TrackingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.session = TrackingSession(self.directory / "first", 8)
        self.image = Image.new("RGB", (640, 360), "white")
        draw = ImageDraw.Draw(self.image)
        for x in range(50, 169, 6):
            draw.line((x, 82, x, 110), "black", 3)
        draw.rectangle((350, 210, 459, 239), fill="blue")
        self.boxes = [
            {"xyxy": [48, 80, 172, 114], "confidence": .85, "class_id": 0},
            {"xyxy": [350, 210, 460, 240], "confidence": .90, "class_id": 0},
        ]

    def ids_by_x(self, result):
        return {
            box["xyxy"][0]: box["track_id"]
            for box in result["boxes"]
        }

    def test_separate_tracks_survive_a_missing_frame_and_select_the_best_crop(self):
        first = self.session.process(
            self.image.filter(ImageFilter.GaussianBlur(4)), {"boxes": self.boxes}, 0, 0
        )
        first_ids = self.ids_by_x(first)
        self.assertEqual(len(set(first_ids.values())), 2)
        missing = self.session.process(self.image, {"boxes": self.boxes[1:]}, 1, .125)
        self.assertEqual(missing["unique_tracks"], 2)
        self.assertEqual(self.ids_by_x(missing), {350: first_ids[350]})
        recovered = self.session.process(self.image, {"boxes": self.boxes}, 2, .25)
        self.assertEqual(self.ids_by_x(recovered), first_ids)

        first_track = self.session.book.tracks[first_ids[48]]
        second_track = self.session.book.tracks[first_ids[350]]
        self.assertEqual(first_track.observations, 2)
        self.assertEqual(first_track.best["frame_index"], 2)
        self.assertEqual(second_track.observations, 3)
        with Image.open(self.session.book.directory / second_track.best["filename"]) as crop:
            self.assertGreater(crop.getpixel((55, 15))[2], 200)

    def test_new_session_has_an_independent_id_counter_and_history(self):
        self.session.process(self.image, {"boxes": self.boxes}, 0, 0)
        independent = TrackingSession(self.directory / "second", 8)
        result = independent.process(self.image, {"boxes": self.boxes[1:]}, 0, 0)
        self.assertEqual(result["unique_tracks"], 1)
        self.assertEqual(result["boxes"][0]["track_id"], 1)
        self.assertEqual(len(self.session.book), 2)
        self.assertEqual(independent.book.tracks[1].observations, 1)


if __name__ == "__main__":
    unittest.main()
