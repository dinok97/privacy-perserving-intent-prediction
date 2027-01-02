import json
from pathlib import Path
import tempfile
import unittest

from training.match_thesis_videos import build_manifest


class BuildManifest(unittest.TestCase):
    def test_builds_existing_manifest_shape_from_feature_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            first = data / "october2025" / "vid_fcdf33f19e6c_features.json"
            second = data / "october2025" / "vid_fcdf33f19e6c_2_features.json"
            first.parent.mkdir(parents=True)
            for export, source in (
                (first, "vid_fcdf33f19e6c.mp4"),
                (second, "vid_fcdf33f19e6c_2.mp4"),
            ):
                export.write_text(
                    json.dumps({"info": {"clip": source, "label": "pass"}}),
                    encoding="utf-8",
                )

            manifest = build_manifest(data)

        self.assertEqual(set(manifest), {"clips"})
        self.assertEqual(len(manifest["clips"]), 2)
        clips = {clip["source_filename"]: clip for clip in manifest["clips"]}
        self.assertEqual(set(clips), {
            "vid_fcdf33f19e6c.mp4",
            "vid_fcdf33f19e6c_2.mp4",
        })
        for clip in clips.values():
            self.assertEqual(set(clip), {
                "source_label", "source_filename", "source_logs", "feature_exports"
            })
            self.assertEqual(clip["source_label"], "pass")
            self.assertEqual(clip["source_logs"], [])
        self.assertEqual(clips["vid_fcdf33f19e6c.mp4"]["feature_exports"], [
            "october2025/vid_fcdf33f19e6c_features.json"
        ])
        self.assertEqual(clips["vid_fcdf33f19e6c_2.mp4"]["feature_exports"], [
            "october2025/vid_fcdf33f19e6c_2_features.json"
        ])

    def test_preserves_feature_clip_name_and_uses_feature_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            export = data / "enter" / "track_features.json"
            export.parent.mkdir()
            export.write_text(
                json.dumps({
                    "info": {
                        "clip": "20250916_095936_id11_enter_2.mp4",
                        "label": "enter",
                    }
                }),
                encoding="utf-8",
            )

            manifest = build_manifest(data, folders=["enter"])

        clip = manifest["clips"][0]
        self.assertEqual(clip["source_label"], "enter")
        self.assertEqual(clip["source_filename"], "20250916_095936_id11_enter_2.mp4")
        self.assertEqual(clip["feature_exports"], ["enter/track_features.json"])


if __name__ == "__main__":
    unittest.main()
