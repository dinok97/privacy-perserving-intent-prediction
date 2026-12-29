"""Tests for training/train_intent.py with the privacy tiers F0-F4.

The clips are real-schema feature files made by the extractor on a synthetic walk, and the
F1-F4 files are written by privacy/strip_features.py, as the pipeline does. The logistic
baseline runs everywhere; the neural-network tests are skipped when PyTorch is not installed.
Run: python -m unittest tests.test_train_intent -v
"""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "training"))
from privacy import strip_features as sf
from tests.test_strip_features import synthetic_features
from training import train_intent as ti

try:
    import torch
except ImportError:
    torch = None

SETTINGS = SimpleNamespace(horizon=1.0, window=0.5, steps=6, max_gap=0.25, epochs=2, patience=2, seed=7)
DATES = ("20261101", "20261102", "20261103", "20261104", "20261105", "20261106")


def write_clip(root, base, date, label, number):
    """Write <folder>/<clip>_features.json plus its F1-F4 files, like the pipeline."""
    clip = f"{date}_cam_{label}_{number}"
    result = copy.deepcopy(base)
    result["info"].update(label=label, clip=clip, clip_video=clip + ".mp4",
                          clip_video_sha256=f"{abs(hash(clip)):064x}")
    folder = root / f"masterdata_{label}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{clip}_features.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    sf.write_tiers(path)
    return path


class TrainWithTiers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        base = synthetic_features()
        cls.paths = [write_clip(cls.root, base, date, label, number)
                     for date in DATES for label in ("enter", "pass") for number in (1, 2)]
        cls.clips, cls.audit = ti.load_clips(cls.root, tiers=ti.TIERS)
        cls.splits = ti.split_clips(cls.clips, seed=42)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def build(self, variant):
        return ti.make_datasets(self.clips, self.splits, SETTINGS, variant)

    def test_split_membership_is_independent_of_clip_order(self):
        reversed_clips = list(reversed(self.clips))
        reversed_splits = ti.split_clips(reversed_clips, seed=42)

        def memberships(clips, splits):
            return {name: {clips[index].feature_path for index in indices}
                    for name, indices in splits.items()}

        self.assertEqual(memberships(self.clips, self.splits), memberships(reversed_clips, reversed_splits))

    def test_hash_names_assign_the_same_group(self):
        first = ti.assign_group(None, "vid_fcdf33f19e6c")
        second = ti.assign_group(None, "vid_fcdf33f19e6c_2")
        self.assertEqual(first, "vid_fcdf33f19e6c")
        self.assertEqual(second, first)

    def test_every_clip_has_all_five_tiers(self):
        self.assertEqual(len(self.clips), len(self.paths))
        for clip in self.clips:
            self.assertEqual(set(clip.tiers), set(ti.TIERS))

    def test_tier_files_are_not_mistaken_for_clips(self):
        self.assertEqual(self.audit["feature_files"], len(self.paths))

    def test_missing_tier_file_excludes_the_clip_and_is_counted(self):
        with tempfile.TemporaryDirectory() as other:
            other = Path(other)
            base = synthetic_features()
            paths = [write_clip(other, base, date, label, 1) for date in DATES for label in ("enter", "pass")]
            paths[0].with_name(paths[0].stem + "_F3.json").unlink()
            clips, audit = ti.load_clips(other, tiers=ti.TIERS)
        self.assertEqual(len(clips), len(paths) - 1)
        self.assertEqual(audit["clips_without_F3_file"], 1)

    def test_all_feature_sets_see_the_same_windows_and_labels(self):
        reference, reference_coverage, _ = self.build("core4")
        for variant in ti.TIERS:
            datasets, coverage, _ = self.build(variant)
            self.assertEqual(coverage, reference_coverage, variant)
            for split in ("train", "validation", "test"):
                np.testing.assert_array_equal(datasets[split][1], reference[split][1], f"{variant} {split}")
                self.assertEqual(datasets[split][0].shape[:2], reference[split][0].shape[:2], f"{variant} {split}")

    def test_each_tier_drops_only_its_own_fields(self):
        names = {tier: set(self.build(tier)[2]) for tier in ti.TIERS}
        for earlier, later in zip(ti.TIERS, ti.TIERS[1:]):
            self.assertLessEqual(names[later], names[earlier], f"{later} should not add fields to {earlier}")

        def has(tier, prefix):
            return any(name.startswith(prefix) for name in names[tier])

        self.assertTrue(has("F0", "pos.bh_ref_px") and not has("F1", "pos.bh_ref_px"))
        self.assertTrue(has("F1", "pose.shoulder_width_bh") and not has("F2", "pose.shoulder_width_bh"))
        self.assertTrue(has("F2", "pose.ankle_sep_bh") and not has("F3", "pose.ankle_sep_bh"))
        self.assertTrue(has("F3", "pos.ground_px") and not has("F4", "pos.ground_px"))
        for kept in ("kin.vx_bh_s", "kin.vy_bh_s", "scene_rel.target.closure_rate_bh_s", "scene_rel.target.dist_bh"):
            self.assertTrue(has("F4", kept), kept)

    def test_f0_keeps_the_pixel_derived_signals_and_f1_does_not(self):
        pixel_derived = {"target_closure_bh_s", "doorward_velocity_bh_s"}
        self.assertLessEqual(pixel_derived, set(self.build("F0")[2]))
        for tier in ("F1", "F2", "F3", "F4"):
            self.assertFalse(pixel_derived & set(self.build(tier)[2]), tier)

    def test_source_manifest_limits_the_clips_to_the_listed_videos(self):
        manifest = Path(self.temp.name) / "manifest.json"
        videos = [
            ("enter", f"{DATES[0]}_cam_enter_1.mp4"),
            ("enter", f"{DATES[0]}_cam_enter_2.mp4"),
            ("pass", f"{DATES[1]}_cam_pass_1.mp4"),
            ("pass", f"{DATES[1]}_cam_pass_2.mp4"),
            ("enter", f"{DATES[5]}_cam_enter_missing.mp4"),
        ]
        manifest.write_text(json.dumps({"clips": [{"source_label": label, "source_filename": name}
                                                  for label, name in videos]}), encoding="utf-8")
        clips, audit = ti.load_clips(self.root, source_videos=ti.read_source_videos(manifest), tiers=ti.TIERS)
        self.assertEqual({clip.source_video for clip in clips},
                         {
                             ("enter", f"{DATES[0]}_cam_enter_1"),
                             ("enter", f"{DATES[0]}_cam_enter_2"),
                             ("pass", f"{DATES[1]}_cam_pass_1"),
                             ("pass", f"{DATES[1]}_cam_pass_2"),
                         })
        self.assertEqual(len(clips), 4)
        self.assertEqual(audit["feature_files_outside_source_cohort"], len(self.paths) - 4)
        self.assertEqual(audit["source_videos_without_feature_files_exported"], 1)
        self.assertEqual(audit["missing_source_videos"],
                         [["enter", f"{DATES[5]}_cam_enter_missing"]])

    def test_selecting_feature_sets_and_models(self):
        self.assertEqual(ti.parse_feature_sets("all"), ti.FEATURE_SETS)
        self.assertEqual(ti.parse_feature_sets("F1, F4"), ("F1", "F4"))
        self.assertEqual(ti.parse_feature_sets("F2-F4"), ("F2", "F3", "F4"))
        self.assertEqual(ti.parse_feature_sets("core4,F0-F1"), ("core4", "F0", "F1"))
        self.assertEqual(ti.parse_models("all"), ("logistic", "gru", "lstm", "cnn"))
        self.assertEqual(ti.parse_models("cnn"), ("cnn",))
        self.assertEqual(ti.parse_models("cnn, lstm, gru"), ("gru", "lstm", "cnn"))
        for bad in ("F4-F1", "F5", "F1-core4", ""):
            with self.assertRaises(ValueError):
                ti.parse_feature_sets(bad)
        with self.assertRaises(ValueError):
            ti.parse_models("gru,svm")

    def test_shared_columns_hold_identical_values_in_every_tier(self):
        """The tier files must be read at the same frames, so a kept column is the same number everywhere."""
        f0, _, names0 = self.build("F0")
        f4, _, names4 = self.build("F4")
        shared = [name for name in names4 if name in names0 and "=" not in name]  # F4 has none of the F0-only columns
        self.assertGreater(len(shared), 10)
        for name in shared:
            np.testing.assert_array_equal(f0["train"][0][..., names0.index(name)],
                                          f4["train"][0][..., names4.index(name)], name)

    def test_logistic_trains_on_every_feature_set(self):
        for variant in ti.FEATURE_SETS:
            datasets, _, _ = self.build(variant)
            model_data, _ = ti.normalize(datasets)
            with tempfile.TemporaryDirectory() as out:
                probabilities = ti.train_logistic(model_data, Path(out), SETTINGS.seed)
            self.assertEqual(probabilities.shape, (len(model_data["test"][1]),), variant)
            self.assertTrue(np.isfinite(probabilities).all(), variant)

    @unittest.skipIf(torch is None, "PyTorch is not installed")
    def test_recurrent_and_cnn_models_map_a_window_to_one_logit(self):
        values = torch.zeros(5, SETTINGS.steps, 9)
        for build in (ti.build_gru, ti.build_lstm, ti.build_cnn):
            self.assertEqual(tuple(build(9)(values).shape), (5,), build.__name__)

    @unittest.skipIf(torch is None, "PyTorch is not installed")
    def test_recurrent_and_cnn_models_train_on_every_feature_set(self):
        for variant in ti.FEATURE_SETS:
            model_data, _ = ti.normalize(self.build(variant)[0])
            for name, train in (("gru", ti.train_gru), ("lstm", ti.train_lstm), ("cnn", ti.train_cnn)):
                with tempfile.TemporaryDirectory() as out:
                    probabilities = train(model_data, Path(out), SETTINGS)
                    self.assertTrue((Path(out) / f"{name}.pt").is_file())
                self.assertEqual(probabilities.shape, (len(model_data["test"][1]),), f"{variant} {name}")
                self.assertTrue(((0 <= probabilities) & (probabilities <= 1)).all(), f"{variant} {name}")


if __name__ == "__main__":
    unittest.main()