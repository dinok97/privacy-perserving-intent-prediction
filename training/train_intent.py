"""
Train and evaluate pedestrian-intent classification models.

Feature sets:
    ``core4``: Four hand-selected baseline signals.
    ``F0``–``F4``: Features available at each privacy tier. The corresponding
    ``*_features_F<n>.json`` files are required.

Hyperparameter tuning is optional. By default, models use their configured
parameters. Pass ``--tune yes`` to select parameters using validation ROC-AUC;
the test set is reserved for final evaluation. Tuning takes longer because it
trains several candidate configurations for each selected model.

Examples:
    Inspect data and split coverage without training::
        python training/train_intent.py --dry-run

    Train logistic regression on the four-signal baseline::
        python training/train_intent.py --model logistic --features core4 --output data/training/logistic-run

    Tune GRU, LSTM, and CNN on F0 features::
        python training/train_intent.py --model gru,lstm,cnn --features F0 --tune yes --output data/training/tuned-run

Each selected feature-set output directory must be empty or not yet exist.
Run ``python training/train_intent.py --help`` for all options.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import re

import numpy as np

if __package__:
    from .match_thesis_videos import read_source_videos
else:
    from match_thesis_videos import read_source_videos


DEFAULT_DATA = Path("data/pipeline_results/data")
FEATURE_NAMES = (
    "target_distance_bh",
    "target_closure_bh_s",
    "target_alignment_deg",
    "doorward_velocity_bh_s",
)
# F0 is <clip>_features.json; F1-F4 are the privacy tiers written next to it as
# <clip>_features_F<n>.json (see privacy/README.md). core4 is the four-signal baseline.
TIERS = ("F0", "F1", "F2", "F3", "F4")
FEATURE_SETS = ("core4", *TIERS)
HIDDEN = 16
DEFAULT_DROPOUT = 0.1
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_WEIGHT_DECAY = 0.0001
DEFAULT_BATCH_SIZE = 32
LOGISTIC_C_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)
NETWORK_HYPERPARAMETER_CONFIGS = (
    {"hidden_size": 8, "dropout": 0.1, "learning_rate": 0.001,
     "weight_decay": 0.0001, "batch_size": 32},
    {"hidden_size": 16, "dropout": 0.1, "learning_rate": 0.001,
     "weight_decay": 0.0001, "batch_size": 32},
    {"hidden_size": 32, "dropout": 0.1, "learning_rate": 0.001,
     "weight_decay": 0.0001, "batch_size": 32},
    {"hidden_size": 16, "dropout": 0.3, "learning_rate": 0.001,
     "weight_decay": 0.0001, "batch_size": 32},
    {"hidden_size": 16, "dropout": 0.1, "learning_rate": 0.0003,
     "weight_decay": 0.0001, "batch_size": 16},
)
DEFAULT_HYPERPARAMETERS = {
    "logistic": {"C": 1.0, "class_weight": "balanced", "max_iter": 1000},
    **{
        model: {
            "hidden_size": HIDDEN,
            "dropout": DEFAULT_DROPOUT,
            "learning_rate": DEFAULT_LEARNING_RATE,
            "weight_decay": DEFAULT_WEIGHT_DECAY,
            "batch_size": DEFAULT_BATCH_SIZE,
        }
        for model in ("gru", "lstm", "cnn")
    },
}
SPLIT_SEED = 42
SUPPORTED_SCHEMAS = ("feat-0.3", "feat-0.4")
LABELS = {"pass": 0, "enter": 1}
TIME_TOLERANCE = 0.0001  # Exported timestamps are rounded to four decimal places.


@dataclass
class Clip:
    group: str
    label: int
    frames: list[dict]
    threshold: list[list[float]] | None
    scene: dict = field(default_factory=dict)
    track_start: dict = field(default_factory=dict)
    feature_path: Path | None = None
    source_video: tuple[str, str] | None = None
    tiers: dict = field(default_factory=dict)  # tier -> {"frames", "scene", "track_start"}


def read_groups(path):
    """Read group assignments from a path (CSV file)"""
    if path is None:
        return None
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"source_clip", "group"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} needs source_clip and group columns")
        for row in reader:
            source = row["source_clip"].strip()
            group = row["group"].strip()
            if not source or not group or source in groups:
                raise ValueError(f"Invalid or repeated source_clip in {path}: {source!r}")
            groups[source] = group
    return groups


# Group assignment task, make sure to use the same groups for training and evaluation, 
# so that clips from the same recording are never split across train/validation/test.
# currently only support grouping based on:
# 1. a CSV file with source_clip and group columns
# 2. video hash in the source_clip name (vid_<hash>_...)
# 3. recording date in the source_clip name (YYYYMMDD_... or ..._YYYYMMDD_...)
# If none of these are available, raise an error and ask the user to supply a CSV file.
def assign_group(groups, source_clip):
    """Return the group for a source clip: from CSV value, video hash, or recording date."""
    if groups is not None:
        if source_clip not in groups:
            raise ValueError(f"No group for {source_clip!r} in the groups CSV")
        group = groups[source_clip]
    else:
        # try to extract a video hash the source clip name.
        # example: 
        # source_clip = vid_abcdef1234567890_1 -> extracted group = vid_abcdef1234567890
        video_hash = re.search(r"(?:^|_)vid_([0-9a-fA-F]+)(?:_\d+)?$", source_clip)
        if video_hash is not None:
            group = f"vid_{video_hash.group(1)}"
        else:
            # try to extract a recording date from the source clip name
            # example: 
            # source_clip = motion_20260605_131200_4s -> extracted group = 20260605
            date = re.search(r"(?:^|_)(\d{8})(?:_|$)", source_clip)
            if date is None:
                raise ValueError(f"No recording date or video hash in {source_clip!r}. Supply --groups-csv.")
            group = date[1]
    return group


def tier_view(data):
    return {"frames": data["frames"], "scene": data.get("scene_summary", {}),
            "track_start": data.get("track_summary", {}).get("causal", {})}


def attach_tiers(path, data, clip, tiers, audit):
    """Load the F1-F4 file of a clip next to its F0 file. False if one is missing or misaligned."""
    clip.tiers["F0"] = tier_view(data)
    for tier in tiers:
        if tier == "F0":
            continue
        source = path.with_name(f"{path.stem}_{tier}.json")
        if not source.is_file():
            audit[f"clips_without_{tier}_file"] += 1
            return False
        view = tier_view(json.loads(source.read_text(encoding="utf-8"))["data"])
        # The tiers only delete keys, so frame order and timestamps must match F0 exactly.
        if [frame.get("t") for frame in view["frames"]] != [frame.get("t") for frame in data["frames"]]:
            audit[f"clips_with_misaligned_{tier}"] += 1
            return False
        clip.tiers[tier] = view
    return True


def load_clips(root, groups=None, *, source_videos=None, tiers=("F0",)):
    """
    Load all *_features.json files under `root`, returning a list of Clip objects and an audit dict.
    
    F0 files drive the labels, groups and split; `tiers` are the extra files every clip must have.
    """
    files = sorted(root.rglob("*_features.json"))
    if not files:
        raise ValueError(f"No *_features.json files found in {root}")

    audit = Counter(feature_files=len(files))
    labels = Counter()
    schemas = Counter()
    matched_sources = set()
    candidates = []
    for path in files:
        document = json.loads(path.read_text(encoding="utf-8"))
        info = document["info"]
        clip_stem = Path(info.get("clip")).stem or path.stem.removesuffix("_features")
        clip_stem = re.sub(r"_undistorted(?=$|_(?:enter|pass|exit)_\d+$)", "", clip_stem)
        clip_stem = re.sub(r"(_(?:enter|pass|exit))_\d+$", r"\1", clip_stem)
        source_video = (str(info["label"]), clip_stem) # set of (clip_label, clip_stem)
        if source_videos is not None and source_video not in source_videos:
            audit["feature_files_outside_source_cohort"] += 1
            continue
        matched_sources.add(source_video)
        schema = info.get("schema_version")
        if schema not in SUPPORTED_SCHEMAS:
            raise ValueError(f"Unsupported feature schema {schema!r} in {path}")
        schemas[schema] += 1
        label = info.get("label")
        labels[label or "missing"] += 1
        if label in LABELS:
            candidates.append((path, info, document["data"], source_video))

    unique_source_videos = list({clip_name for _, clip_name in source_videos}) if source_videos is not None else []
    unique_matched_sources = list({clip_name for _, clip_name in matched_sources}) if source_videos is not None else []
    if source_videos is not None:
        if not matched_sources:
            raise ValueError(f"No feature exports in {root} match the requested source videos.")
        missing_source_videos = sorted(source_videos - matched_sources)
        audit["feature_files_without_exit_label"] = len(candidates)
        audit["source_videos_total"] = len(unique_source_videos)
        audit["source_videos_with_feature_files_exported"] = len(unique_matched_sources)
        audit["source_videos_without_feature_files_exported"] = len(unique_matched_sources) - len(unique_matched_sources)
        audit["missing_source_videos"] = [[label, clip_stem] for label, clip_stem in missing_source_videos]
        audit.setdefault("feature_files_outside_source_cohort", 0)

    audit["non_enter_or_pass_labels"] = labels.total() - len(candidates)

    clips = []
    for path, info, data, source_video in candidates:
        _, source_clip = source_video
        group = assign_group(groups, source_clip)
        scene = data.get("scene_summary", {})
        target = scene.get("target", {})
        track_start = data.get("track_summary", {}).get("causal", {})
        if info["schema_version"] == "feat-0.3":
            backfill_motion(data["frames"], info)
            audit["legacy_clips_backfilled"] += 1
        clip = Clip(
            group, 
            LABELS[info["label"]], 
            data["frames"],
            target.get("segment_px"), 
            scene, 
            track_start, 
            feature_path=path,
            source_video=source_video
        )
        if attach_tiers(path, data, clip, tiers, audit):
            clips.append(clip)
    return clips, {"input_labels": dict(labels), "input_schemas": dict(schemas), **audit}


def number(value):
    """Convert a value to a float, returning NaN for non-numeric or infinite values."""
    return float(value) if isinstance(value, (int, float)) and np.isfinite(value) else np.nan


def backfill_motion(frames, info):
    """Recover the added 0.4 channels from the rounded values in a 0.3 export."""
    meta = info.get("trajectory_meta", {})
    fps = number(meta.get("effective_fps") or meta.get("record_fps"))
    lag = max(1, int(info.get("params", {}).get("closure_rate_lag_frames", 3)))
    for index, frame in enumerate(frames):
        if not frame.get("detected"):
            continue
        if index:
            prior = frames[index - 1]
            point = np.asarray(frame.get("pos", {}).get("ground_px"), dtype=float)
            prior_point = np.asarray(prior.get("pos", {}).get("ground_px"), dtype=float)
            elapsed = number(frame.get("t")) - number(prior.get("t"))
            if (elapsed > 0 and point.shape == prior_point.shape == (2,)
                    and np.isfinite(point).all() and np.isfinite(prior_point).all()):
                vx, vy = (point - prior_point) / elapsed
                kin = frame.setdefault("kin", {})
                kin.setdefault("vx", float(vx))
                kin.setdefault("vy", float(vy))
        if index >= lag:
            prior = frames[index - lag]
            target = frame.get("scene_rel", {}).get("target", {})
            current_dist = number(target.get("dist_px"))
            prior_dist = number(prior.get("scene_rel", {}).get("target", {}).get("dist_px"))
            elapsed = lag / fps if fps > 0 else number(frame.get("t")) - number(prior.get("t"))
            if elapsed > 0 and np.isfinite(current_dist) and np.isfinite(prior_dist):
                target.setdefault("closure_rate", (prior_dist - current_dist) / elapsed)


def flatten_features(value, name):
    """Yield scalar and categorical features with stable paths for arrays."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "inside_exit_idx":
                yield f"{name}.inside_exit", float(child is not None)
            elif key != "exit_idx":
                yield from flatten_features(child, f"{name}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from flatten_features(child, f"{name}[{index}]")
    elif isinstance(value, str):
        yield name, value
    else:
        numeric = number(value)
        if np.isfinite(numeric):
            yield name, numeric


def sample_window(clip, horizon, duration, steps, max_gap, *, bounds=None):
    """Return core signals and the selected source frames, with None for gaps."""
    observations = [frame for frame in clip.frames if frame.get("detected")]
    if not observations:
        return None
    times = np.array([number(frame.get("t")) for frame in observations])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        return None

    targets = [frame.get("scene_rel", {}).get("target", {}) for frame in observations]
    distances = np.array([number(target.get("dist_px")) for target in targets])
    if bounds is None:
        if clip.label == LABELS["enter"]:
            if not np.isfinite(distances).any():
                return None
            event = times[np.nanargmin(distances)]
        else:
            event = times[-1]
        end = event - horizon
        start = end - duration
    else:
        start, end = bounds
    clip_start = number(clip.frames[0].get("t"))
    if not np.isfinite(clip_start) or start < clip_start - TIME_TOLERANCE:
        return None

    values = []
    used_times = []
    used_frames = []
    previous = None
    segment = np.asarray(clip.threshold, dtype=float)
    normal = None
    if segment.shape == (2, 2) and np.isfinite(segment).all():
        tangent = segment[1] - segment[0]
        length = np.linalg.norm(tangent)
        if length > 0:
            normal = np.array([-tangent[1], tangent[0]]) / length

    for time, frame, target, distance in zip(times, observations, targets, distances):
        if time > end + TIME_TOLERANCE:
            break
        pos = frame.get("pos", {})
        point = np.asarray(pos.get("ground_px"), dtype=float)
        if pos.get("reliable") is False or point.shape != (2,) or not np.isfinite(point).all():
            continue
        height = number(pos.get("bh_ref_px"))
        closure = velocity = np.nan
        if previous is not None and height > 0:
            prev_time, prev_point, prev_distance = previous
            elapsed = time - prev_time
            if elapsed <= max_gap + TIME_TOLERANCE:
                closure = (distance - prev_distance) / elapsed / height
                if normal is not None:
                    towards_door = np.dot(segment.mean(axis=0) - prev_point, normal)
                    velocity = np.dot(point - prev_point, normal) * np.sign(towards_door) / elapsed / height
        previous = time, point, distance
        if time >= start - TIME_TOLERANCE:
            used_times.append(time)
            values.append((number(target.get("dist_bh")), closure,
                           number(target.get("align_deg")), velocity))
            used_frames.append(frame)

    if len(values) < 3:
        return None
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values[:, 0]).any():
        return None
    used_times = np.asarray(used_times)
    # Match each grid point to the nearest detection inside the observed window.
    # A masked row preserves gaps without filling them from after the cutoff.
    offsets = np.abs(used_times[None, :] - np.linspace(start, end, steps)[:, None])
    nearest = offsets.argmin(axis=1)
    sequence = values[nearest].copy()
    missing = offsets.min(axis=1) > max_gap / 2 + TIME_TOLERANCE
    sequence[missing] = np.nan
    if not np.isfinite(sequence[:, 0]).any():
        return None
    return sequence, [None if unavailable else used_frames[index]
                      for index, unavailable in zip(nearest, missing)]


def prepare_window(clip, horizon, duration, steps, max_gap, feature_set="core4", *, bounds=None, include_3d=False):
    """Build a fixed-size sequence ending at the requested time before the event."""
    sampled = sample_window(clip, horizon, duration, steps, max_gap, bounds=bounds)
    if sampled is None:
        return None
    sequence, frames = sampled
    if feature_set == "core4":
        return sequence

    # The window is chosen once, on the F0 file (it needs ground_px, dist_px and bh_ref_px,
    # which F1/F4 remove). Every tier then reads the same frame indices from its own file,
    # so all models see the same clips, time steps and labels and differ only in the fields kept.
    index_of = {id(frame): index for index, frame in enumerate(clip.frames)}
    view = clip.tiers[feature_set]
    # Whole-clip 3D estimates in the scene summary are hindsight, so they never enter the model.
    scene = {key: value for key, value in view["scene"].items() if key != "geometry_3d"}
    blocks = ("pos", "kin", "pose", "scene_rel", *(("geometry_3d",) if include_3d else ()))
    context = dict(flatten_features(scene, "scene_summary"))
    context.update(flatten_features(view["track_start"], "track_summary.causal"))
    rows = []
    for core, frame in zip(sequence, frames):
        row = {}
        if frame is not None:
            row.update(context)
            tier_frame = view["frames"][index_of[id(frame)]]
            for block in blocks:
                row.update(flatten_features(tier_frame.get(block), block))
            if feature_set == "F0":
                # The unfiltered baseline also gets the two signals computed from the pixel fields
                # (closure rate and door-normal velocity); F1-F4 lack the fields they are computed from.
                for column in (1, 3):
                    if np.isfinite(core[column]):
                        row[FEATURE_NAMES[column]] = float(core[column])
        rows.append(row)
    return rows


def split_clips(clips, seed=SPLIT_SEED, holdout_group=None):
    """Split clips reproducibly for a given seed, independent of input ordering."""
    from sklearn.model_selection import StratifiedGroupKFold

    labels = np.array([clip.label for clip in clips])
    groups = np.array([clip.group for clip in clips])
    if len(set(groups)) < 3 or len(set(labels)) != 2:
        raise ValueError("At least three recording groups and both classes are required.")

    indices = np.asarray(sorted(
        range(len(clips)),
        key=lambda index: (clips[index].group, clips[index].source_video or ("", ""),
                           str(clips[index].feature_path or ""), clips[index].label),
    ))

    def validation_folds(indices, minimum):
        n = min(5, len(set(groups[indices])))
        if n < minimum:
            raise ValueError("Too few groups remain for the requested split.")
        splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
        return [indices[held] for _, held in splitter.split(indices, labels[indices], groups[indices])]

    if holdout_group is None:
        test, validation, *_ = validation_folds(indices, minimum=3)
    else:
        test = indices[groups == holdout_group]
        if not len(test):
            raise ValueError(f"No clips have holdout group {holdout_group!r}")
        validation = validation_folds(indices[groups != holdout_group], minimum=2)[0]
    train = np.setdiff1d(indices, np.concatenate((test, validation)))
    return {"train": train, "validation": validation, "test": test}


def make_datasets(clips, splits, args, feature_set="core4"):
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}")
    if feature_set in TIERS and any(feature_set not in clip.tiers for clip in clips):
        raise ValueError(f"The {feature_set} files were not loaded; pass tiers including it to load_clips.")
    include_3d = getattr(args, "include_3d", False)
    windows = {}
    coverage = {}
    for name, indices in splits.items():
        retained, labels = [], []
        sources, retained_sources = set(), set()
        for index in indices:
            clip = clips[index]
            if clip.source_video is not None:
                sources.add(clip.source_video)
            sequence = prepare_window(clip, args.horizon, args.window, args.steps, args.max_gap, feature_set,
                                      include_3d=include_3d)
            if sequence is not None:
                retained.append(sequence)
                labels.append(clip.label)
                if clip.source_video is not None:
                    retained_sources.add(clip.source_video)
        coverage[name] = {
            "groups": sorted({clips[i].group for i in indices}),
            "source_videos": len(sources),
            "eligible_source_videos": len(retained_sources),
            "eligible": {label: labels.count(code) for label, code in LABELS.items()},
            "excluded_by_window": len(indices) - len(retained),
        }
        windows[name] = retained, np.asarray(labels, dtype=int)
    if feature_set == "core4":
        datasets = {
            split: (np.asarray(sequences, dtype=np.float32).reshape(-1, args.steps, len(FEATURE_NAMES)), labels)
            for split, (sequences, labels) in windows.items()
        }
        return datasets, coverage, list(FEATURE_NAMES)

    datasets, feature_names = encode_full_features(windows, args.steps)
    if include_3d and feature_set == "F0" and not any(name.startswith("geometry_3d.") for name in feature_names):
        raise ValueError("The selected windows have no per-frame 3D features. Run without --include-3d, "
                         "or export the clips with LingBot depth first.")
    return datasets, coverage, feature_names


def encode_full_features(windows, steps):
    from sklearn.feature_extraction import DictVectorizer

    train, _ = windows["train"]
    if not train:
        return {split: (np.empty((len(sequences), steps, 0), dtype=np.float32), labels)
                for split, (sequences, labels) in windows.items()}, []
    encoder = DictVectorizer(sparse=False, dtype=np.float32)
    encoder.fit(row for sequence in train for row in sequence)
    names = encoder.get_feature_names_out().tolist()
    numeric_defaults = {name: np.nan for name in names if "=" not in name}
    datasets = {}
    for split, (sequences, labels) in windows.items():
        if not sequences:
            datasets[split] = np.empty((0, steps, len(names)), dtype=np.float32), labels
            continue
        rows = [row for sequence in sequences for row in sequence]
        encoded = encoder.transform({**numeric_defaults, **row} for row in rows)
        encoded[[not row for row in rows]] = np.nan
        datasets[split] = encoded.reshape(-1, steps, len(names)), labels
    return datasets, names


def normalize(datasets):
    train, _ = datasets["train"]
    flat = train.reshape(-1, train.shape[-1])
    columns = [column[np.isfinite(column)] for column in flat.T]
    medians = np.array([np.median(column) if len(column) else 0.0 for column in columns], dtype=np.float32)
    imputed = np.where(np.isfinite(flat), flat, medians)
    mean = imputed.mean(axis=0)
    scale = imputed.std(axis=0)
    scale[scale < 1e-6] = 1.0
    normalized = {}
    for split, (values, labels) in datasets.items():
        available = np.isfinite(values)
        imputed = np.where(available, values, medians)
        features = np.concatenate(((imputed - mean) / scale, available.astype(np.float32)), axis=-1)
        normalized[split] = features, labels
    return normalized, {"median": medians.tolist(), "mean": mean.tolist(), "scale": scale.tolist()}


def aggregate(values):
    return np.concatenate((values.mean(axis=1), values.var(axis=1), values[:, -1]), axis=1)


def train_logistic(datasets, output, seed, hyperparameters=None):
    import joblib
    from sklearn.linear_model import LogisticRegression

    params = hyperparameters or DEFAULT_HYPERPARAMETERS["logistic"]
    train, labels = datasets["train"]
    model = LogisticRegression(
        C=params["C"],
        class_weight=params["class_weight"],
        max_iter=params["max_iter"],
        random_state=seed,
    )
    model.fit(aggregate(train), labels)
    joblib.dump(model, output / "logistic.joblib")
    return model.predict_proba(aggregate(datasets["test"][0]))[:, 1]


def build_gru(input_size, hidden_size=HIDDEN, dropout=DEFAULT_DROPOUT):
    from torch import nn

    class IntentGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(input_size, hidden_size=hidden_size, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

        def forward(self, values):  # values: (batch, steps, channels)
            _, hidden = self.gru(values)
            return self.head(hidden[-1]).squeeze(-1)

    return IntentGRU()


def build_lstm(input_size, hidden_size=HIDDEN, dropout=DEFAULT_DROPOUT):
    from torch import nn

    class IntentLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size=hidden_size, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

        def forward(self, values):  # values: (batch, steps, channels)
            _, (hidden, _) = self.lstm(values)
            return self.head(hidden[-1]).squeeze(-1)

    return IntentLSTM()


def build_cnn(input_size, hidden_size=HIDDEN, dropout=DEFAULT_DROPOUT):
    """Two 1D convolutions along time, global average pooling, linear output (as in Jesper, Sec. 4.6.1)."""
    from torch import nn

    class IntentCNN(nn.Module):
        def __init__(self):
            super().__init__()
            # padding=1 keeps the number of time steps; the kernel size of 3 is our choice
            # (the thesis does not state it).
            self.conv = nn.Sequential(
                nn.Conv1d(input_size, hidden_size, kernel_size=3, padding=1), nn.ReLU(),
                nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1), nn.ReLU(),
            )
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

        def forward(self, values):  # values: (batch, steps, channels)
            features = self.conv(values.transpose(1, 2))  # Conv1d wants (batch, channels, steps)
            return self.head(features.mean(dim=2)).squeeze(-1)  # average over time

    return IntentCNN()


def train_network(
    name,
    build,
    datasets,
    output,
    args,
    hyperparameters=None,
    *,
    prediction_split="test",
    save_model=True,
):
    """Shared training loop for the GRU, 1D-CNN, and LSTM: same data, loss, optimiser and early stopping."""
    from copy import deepcopy
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    params = hyperparameters or DEFAULT_HYPERPARAMETERS[name]
    requested = getattr(args, "device", "auto")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested)
    patience = getattr(args, "patience", 5)
    torch.manual_seed(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(4)

    tensors = {
        split: (torch.from_numpy(values), torch.tensor(labels, dtype=torch.float32))
        for split, (values, labels) in datasets.items()
    }
    x_train, y_train = tensors["train"]
    x_val, y_val = (tensor.to(device) for tensor in tensors["validation"])
    model = build(
        x_train.shape[-1],
        hidden_size=params["hidden_size"],
        dropout=params["dropout"],
    ).to(device)
    batches = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=params["batch_size"],
        shuffle=True,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params["learning_rate"],
        weight_decay=params["weight_decay"],
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=((1 - y_train).sum() / y_train.sum()).to(device))
    best_loss = float("inf")
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        for features, labels in batches:
            optimizer.zero_grad()
            criterion(model(features.to(device)), labels.to(device)).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = criterion(model(x_val), y_val).item()
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_state = deepcopy(model.state_dict())
        elif best_state is not None and epoch - best_epoch >= patience:
            break
    if best_state is None:
        raise RuntimeError(f"{name} training did not produce a finite validation loss.")
    model.load_state_dict(best_state)
    if save_model:
        torch.save(
            {
                "state_dict": best_state,
                "input_size": x_train.shape[-1],
                "hidden_size": params["hidden_size"],
                "hyperparameters": params,
                "best_epoch": best_epoch + 1,
            },
            output / f"{name}.pt",
        )
    with torch.no_grad():
        return model(tensors[prediction_split][0].to(device)).sigmoid().cpu().numpy()


def train_gru(datasets, output, args, hyperparameters=None, **kwargs):
    return train_network("gru", build_gru, datasets, output, args, hyperparameters, **kwargs)


def train_lstm(datasets, output, args, hyperparameters=None, **kwargs):
    return train_network("lstm", build_lstm, datasets, output, args, hyperparameters, **kwargs)


def train_cnn(datasets, output, args, hyperparameters=None, **kwargs):
    return train_network("cnn", build_cnn, datasets, output, args, hyperparameters, **kwargs)


def tune_hyperparameters(name, datasets, output, args):
    """Choose model parameters by validation ROC-AUC without using test data."""
    if name == "logistic":
        from sklearn.linear_model import LogisticRegression

        candidates = [
            {"C": value, "class_weight": "balanced", "max_iter": 1000}
            for value in LOGISTIC_C_VALUES
        ]
        train_values, train_labels = datasets["train"]
        validation_values, validation_labels = datasets["validation"]
        train_features = aggregate(train_values)
        validation_features = aggregate(validation_values)
        scores = []
        for params in candidates:
            model = LogisticRegression(
                C=params["C"],
                class_weight=params["class_weight"],
                max_iter=params["max_iter"],
                random_state=args.seed,
            )
            model.fit(train_features, train_labels)
            probabilities = model.predict_proba(validation_features)[:, 1]
            scores.append(evaluate(validation_labels, probabilities)["roc_auc"])
    elif name in ("gru", "lstm", "cnn"):
        candidates = [dict(params) for params in NETWORK_HYPERPARAMETER_CONFIGS]
        trainers = {"gru": train_gru, "lstm": train_lstm, "cnn": train_cnn}
        scores = []
        for params in candidates:
            probabilities = trainers[name](
                datasets,
                output,
                args,
                params,
                prediction_split="validation",
                save_model=False,
            )
            scores.append(evaluate(datasets["validation"][1], probabilities)["roc_auc"])
    else:
        raise ValueError(f"Unknown model for hyperparameter tuning: {name}")

    best_index = max(range(len(scores)), key=scores.__getitem__)
    return candidates[best_index], {
        "selected": candidates[best_index],
        "validation_roc_auc": float(scores[best_index]),
        "candidates_evaluated": len(candidates),
    }


def evaluate(labels, probabilities):
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

    predicted = probabilities >= 0.5
    return {
        "balanced_accuracy": balanced_accuracy_score(labels, predicted),
        "f1_enter": f1_score(labels, predicted, zero_division=0),
        "roc_auc": roc_auc_score(labels, probabilities),
        "confusion_matrix_pass_enter": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }


MODEL_NAMES = ("logistic", "gru", "lstm", "cnn")


def parse_models(spec):
    """'all', one model, or a comma-separated list such as 'gru,cnn'. Returns the models in a fixed order."""
    names = {part.strip().lower() for part in spec.split(",") if part.strip()}
    unknown = names - {"all", *MODEL_NAMES}
    if not names or unknown:
        raise ValueError(f"Unknown model {sorted(unknown) or spec!r}; use all or any of {', '.join(MODEL_NAMES)}.")
    return MODEL_NAMES if "all" in names else tuple(name for name in MODEL_NAMES if name in names)


def parse_feature_sets(spec):
    """'all', names, or ranges, comma-separated: 'F1,F4', 'F0-F4', 'F2-F4', 'core4,F0-F2'."""
    chosen = set()
    for part in (part.strip() for part in spec.split(",")):
        token = part.upper().replace("CORE4", "core4")
        low, dash, high = token.partition("-")
        if token == "ALL":
            chosen.update(FEATURE_SETS)
        elif token in FEATURE_SETS:
            chosen.add(token)
        elif dash and low in TIERS and high in TIERS and TIERS.index(low) <= TIERS.index(high):
            chosen.update(TIERS[TIERS.index(low):TIERS.index(high) + 1])
        else:
            raise ValueError(f"Unknown feature set {part!r}; use all, core4, F0-F4 or a range like F2-F4.")
    return tuple(name for name in FEATURE_SETS if name in chosen)


def argument(parser_function):
    def convert(text):
        try:
            return parser_function(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError(str(error)) from None
    return convert


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=Path("data/training/intent"),
                        help="Each feature set is written to its own subfolder, e.g. <output>/F2")
    parser.add_argument("--model", type=argument(parse_models), default=MODEL_NAMES, metavar="MODELS",
                        help="all (default), one of logistic, gru, lstm, cnn, or a comma-separated list such as gru,lstm")
    parser.add_argument("--features", type=argument(parse_feature_sets), default=FEATURE_SETS, metavar="SETS",
                        help="all (default) = core4 and F0-F4; or names and ranges such as F1,F4 / F2-F4 / "
                                "core4,F0-F2. core4 = four-signal baseline; F0-F4 = every field kept by that "
                                "privacy tier (needs the *_features_F<n>.json files next to the exports)")
    parser.add_argument("--include-3d", action="store_true",
                        help="Add the per-frame LingBot 3D features (geometry_3d) to F0-F4. F1-F4 keep only the "
                                "3D fields their tier does not strip. Whole-clip 3D estimates are never used.")
    parser.add_argument("--horizon", type=float, default=1.0, help="Seconds before the event")
    parser.add_argument("--window", type=float, default=0.5, help="Seconds of observed motion")
    parser.add_argument("--steps", type=int, default=6, help="Samples in each model input window")
    parser.add_argument("--max-gap", type=float, default=0.25, help="Maximum gap for motion derivatives, in seconds")
    parser.add_argument("--groups-csv", type=Path, help="Optional source_clip,group mapping")
    parser.add_argument("--source-manifest", type=Path,
                        help="Only use the source videos in this manifest, e.g. Jesper's cohort from "
                                "match_thesis_videos.py (default: every export). The notebook uses it by default.")
    parser.add_argument("--holdout-group", help="Use one whole camera or layout group for testing")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5, help="Epochs without validation improvement before stopping")
    parser.add_argument("--tune", choices=("yes", "no"), default="no",
                        help="Tune model hyperparameters using validation ROC-AUC (default: no)")
    parser.add_argument("--device", default="auto", help="auto (GPU if available), cpu or cuda")
    parser.add_argument("--seed", type=int, default=42,
                        help="Model training seed; train/validation/test assignment always uses seed 42 for reproducibility")
    parser.add_argument("--dry-run", action="store_true", help="Inspect data and split coverage without fitting a model")
    args = parser.parse_args()
    return parser, args


def main():
    parser, args = parse_args()
    
    if not all(np.isfinite(v) and v > 0 for v in (args.horizon, args.window, args.max_gap)):
        parser.error("--horizon, --window and --max-gap must be positive and finite")
    if args.steps < 3 or args.epochs < 1 or args.patience < 1:
        parser.error("--steps must be at least 3 and --epochs and --patience must be positive")

    variants, models = args.features, args.model
    outputs = {variant: args.output / variant for variant in variants}
    if not args.dry_run:
        for output in outputs.values():  
            # check every folder before the first model is trained
            if output.exists() and any(output.iterdir()):
                parser.error(f"Choose an empty --output directory for this run ({output} is not empty).")
        if set(models) & {"gru", "lstm", "cnn"}:
            try:
                import torch  # Check PyTorch before writing any model files.
            except ImportError:
                parser.error("Install PyTorch to train the GRU, LSTM or 1D-CNN.")

    tiers = tuple(dict.fromkeys(("F0", *(variant for variant in variants if variant in TIERS))))
    if args.source_manifest is not None and not args.source_manifest.is_file():
        parser.error(f"{args.source_manifest} not found. Create it with training/match_thesis_videos.py.")
    
    clips, audit = load_clips(root=args.data, 
                              groups=read_groups(args.groups_csv),
                              source_videos=read_source_videos(args.source_manifest), 
                              tiers=tiers)
    splits = split_clips(clips, SPLIT_SEED, args.holdout_group)  # one split shared by every feature set
    
    reference = None
    for variant in variants:
        datasets, coverage, feature_names = make_datasets(clips, splits, args, variant)
        if reference is None:
            reference = coverage
        elif coverage != reference:  # cannot happen while windows come from F0; guards the comparison
            parser.error(f"{variant} saw different clips than {variants[0]}; the models would not be comparable.")
        
        report = {
            "horizon_s": args.horizon, "window_s": args.window, "steps": args.steps,
            "max_gap_s": args.max_gap, "seed": args.seed, "split_seed": SPLIT_SEED,
            "include_3d": args.include_3d, "split": coverage, "audit": audit,
            "source_manifest": str(args.source_manifest) if args.source_manifest else None,
            "grouping": "provided" if args.groups_csv else "recording_date", "feature_set": variant,
            "feature_count": len(feature_names),
            "feature_order": [*feature_names, *(name + "_available" for name in feature_names)],
        }
        shown = {key: value for key, value in report.items() if key != "feature_order"}
        if variant != variants[0]:  # the split and audit are identical, so print them once
            shown = {key: shown[key] for key in ("feature_set", "feature_count")}
        print(json.dumps(shown, indent=2), flush=True) # print information to console
        
        if args.dry_run:
            continue
        if any(len(set(labels)) != 2 for _, labels in datasets.values()):
            parser.error("Every split needs usable enter and pass windows. Check coverage or choose another horizon.")
        
        output = outputs[variant]
        output.mkdir(parents=True, exist_ok=True)
        datasets, report["normalization"] = normalize(datasets)
        report["test_metrics"] = {}
        tune = args.tune == "yes"
        selected_hyperparameters = {
            name: dict(DEFAULT_HYPERPARAMETERS[name]) for name in models
        }
        tuning_results = {}
        if tune:
            for name in models:
                selected_hyperparameters[name], tuning_results[name] = tune_hyperparameters(
                    name, datasets, output, args
                )
        for name, params in selected_hyperparameters.items():
            if name != "logistic":
                params["epochs"] = args.epochs
                params["patience"] = args.patience
        report["hyperparameters"] = selected_hyperparameters
        report["hyperparameter_tuning"] = {
            "enabled": tune,
            "selection_metric": "validation_roc_auc" if tune else None,
            "results": tuning_results,
        }
        trainers = {
            "logistic": lambda: train_logistic(
                datasets, output, args.seed, selected_hyperparameters["logistic"]
            ),
            "gru": lambda: train_gru(
                datasets, output, args, selected_hyperparameters["gru"]
            ),
            "lstm": lambda: train_lstm(
                datasets, output, args, selected_hyperparameters["lstm"]
            ),
            "cnn": lambda: train_cnn(
                datasets, output, args, selected_hyperparameters["cnn"]
            ),
            }
        
        # train and evaluate the model
        for model in models:
            true_labels = datasets["test"][1]
            probabilities = trainers[model]()
            report["test_metrics"][model] = evaluate(true_labels, probabilities)
        
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["test_metrics"], indent=2))


if __name__ == "__main__":
    main()