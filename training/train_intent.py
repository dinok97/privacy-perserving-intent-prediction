"""Train binary pedestrian-intent baselines from exported feature JSON files."""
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
    from .match_thesis_videos import read_source_videos, source_video_key
else:
    from match_thesis_videos import read_source_videos, source_video_key


DEFAULT_DATA = Path("data/pipeline_results/data")
FEATURE_NAMES = (
    "target_distance_bh",
    "target_closure_bh_s",
    "target_alignment_deg",
    "doorward_velocity_bh_s",
)
FEATURE_SETS = ("full", "core4")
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


def read_groups(path):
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


def load_clips(root, groups=None, *, source_videos=None):
    files = sorted(root.rglob("*_features.json"))
    if not files:
        raise ValueError(f"No *_features.json files found in {root}")

    audit = Counter(feature_files=len(files))
    labels = Counter()
    schemas = Counter()
    matched_sources = set()
    video_labels = {}
    candidates = []
    for path in files:
        document = json.loads(path.read_text(encoding="utf-8"))
        info = document["info"]
        folder = path.relative_to(root).parts[0]
        clip_name = info.get("clip") or path.stem.removesuffix("_features")
        source_video = source_video_key(folder, clip_name)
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
        if folder in ("masterdata_enter", "masterdata_pass") and label != folder.removeprefix("masterdata_"):
            audit["labels_differing_from_source_folder"] += 1
        video_hash = info.get("clip_video_sha256")
        if video_hash:
            video_labels.setdefault(video_hash, set()).add(label)
        else:
            audit["files_without_video_hash"] += 1
        if label in LABELS:
            candidates.append((path, info, document["data"], source_video))

    if source_videos is not None:
        if not matched_sources:
            raise ValueError(f"No feature exports in {root} match the requested source videos.")
        audit["source_videos_requested"] = len(source_videos)
        audit["source_videos_with_exports"] = len(matched_sources)
        audit["source_videos_without_exports"] = len(source_videos - matched_sources)
        audit.setdefault("feature_files_outside_source_cohort", 0)

    conflicts = {key for key, values in video_labels.items() if len(values) > 1}
    audit["conflicting_video_hashes"] = len(conflicts)
    audit["non_binary_labels"] = labels.total() - len(candidates)
    newest_hashes = {info.get("clip_video_sha256") for _, info, _, _ in candidates
                     if info["schema_version"] == "feat-0.4"}
    seen = set()
    clips = []
    for path, info, data, source_video in candidates:
        video_hash = info.get("clip_video_sha256")
        if video_hash in conflicts:
            audit["conflicting_clips_excluded"] += 1
            continue
        if video_hash and (video_hash in seen or
                           (video_hash in newest_hashes and info["schema_version"] == "feat-0.3")):
            audit["repeated_clips_excluded"] += 1
            continue
        if video_hash:
            seen.add(video_hash)

        _, source_clip = source_video
        if groups is not None:
            if source_clip not in groups:
                raise ValueError(f"No group for {source_clip!r} in the groups CSV")
            group = groups[source_clip]
        else:
            date = re.match(r"^(\d{8})_", source_clip)
            if date is None:
                raise ValueError(f"No recording date in {source_clip!r}. Supply --groups-csv.")
            group = date[1]
        scene = data.get("scene_summary", {})
        target = scene.get("target", {})
        track_start = data.get("track_summary", {}).get("causal", {})
        if info["schema_version"] == "feat-0.3":
            backfill_motion(data["frames"], info)
            audit["legacy_clips_backfilled"] += 1
        clips.append(Clip(group, LABELS[info["label"]], data["frames"],
                          target.get("segment_px"), scene, track_start, feature_path=path,
                          source_video=source_video))
    return clips, {"input_labels": dict(labels), "input_schemas": dict(schemas), **audit}


def number(value):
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


def prepare_window(clip, horizon, duration, steps, max_gap, feature_set="core4", *, bounds=None):
    """Build a fixed-size sequence ending at the requested time before the event."""
    sampled = sample_window(clip, horizon, duration, steps, max_gap, bounds=bounds)
    if sampled is None:
        return None
    sequence, frames = sampled
    if feature_set == "core4":
        return sequence

    context = dict(flatten_features(clip.scene, "scene_summary"))
    context.update(flatten_features(clip.track_start, "track_summary.causal"))
    rows = []
    for core, frame in zip(sequence, frames):
        row = {}
        if frame is not None:
            row.update(context)
            for block in ("pos", "kin", "pose", "scene_rel"):
                row.update(flatten_features(frame.get(block), block))
            for column in (1, 3):
                if np.isfinite(core[column]):
                    row[FEATURE_NAMES[column]] = float(core[column])
        rows.append(row)
    return rows


def split_clips(clips, seed, holdout_group=None):
    from sklearn.model_selection import StratifiedGroupKFold

    labels = np.array([clip.label for clip in clips])
    groups = np.array([clip.group for clip in clips])
    if len(set(groups)) < 3 or len(set(labels)) != 2:
        raise ValueError("At least three recording groups and both classes are required.")

    def validation_folds(indices, minimum):
        n = min(5, len(set(groups[indices])))
        if n < minimum:
            raise ValueError("Too few groups remain for the requested split.")
        splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
        return [indices[held] for _, held in splitter.split(indices, labels[indices], groups[indices])]

    indices = np.arange(len(clips))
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
    windows = {}
    coverage = {}
    for name, indices in splits.items():
        retained, labels = [], []
        sources, retained_sources = set(), set()
        for index in indices:
            clip = clips[index]
            if clip.source_video is not None:
                sources.add(clip.source_video)
            sequence = prepare_window(clip, args.horizon, args.window, args.steps, args.max_gap, feature_set)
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


def train_logistic(datasets, output, seed):
    import joblib
    from sklearn.linear_model import LogisticRegression

    train, labels = datasets["train"]
    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
    model.fit(aggregate(train), labels)
    joblib.dump(model, output / "logistic.joblib")
    return model.predict_proba(aggregate(datasets["test"][0]))[:, 1]


def train_gru(datasets, output, args):
    from copy import deepcopy
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)

    class IntentGRU(nn.Module):
        def __init__(self, input_size):
            super().__init__()
            self.gru = nn.GRU(input_size, hidden_size=32, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(32, 1))

        def forward(self, values):
            _, hidden = self.gru(values)
            return self.head(hidden[-1]).squeeze(-1)

    tensors = {
        split: (torch.from_numpy(values), torch.tensor(labels, dtype=torch.float32))
        for split, (values, labels) in datasets.items()
    }
    x_train, y_train = tensors["train"]
    x_val, y_val = tensors["validation"]
    model = IntentGRU(x_train.shape[-1])
    batches = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    criterion = nn.BCEWithLogitsLoss(pos_weight=(1 - y_train).sum() / y_train.sum())
    best_loss = float("inf")
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        for features, labels in batches:
            optimizer.zero_grad()
            criterion(model(features), labels).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = criterion(model(x_val), y_val).item()
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_state = deepcopy(model.state_dict())
        elif best_state is not None and epoch - best_epoch >= 5:
            break
    if best_state is None:
        raise RuntimeError("GRU training did not produce a finite validation loss.")
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "input_size": x_train.shape[-1], "hidden_size": 32,
                "best_epoch": best_epoch + 1}, output / "gru.pt")
    with torch.no_grad():
        return model(tensors["test"][0]).sigmoid().numpy()


def evaluate(labels, probabilities):
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

    predicted = probabilities >= 0.5
    return {
        "balanced_accuracy": balanced_accuracy_score(labels, predicted),
        "f1_enter": f1_score(labels, predicted, zero_division=0),
        "roc_auc": roc_auc_score(labels, probabilities),
        "confusion_matrix_pass_enter": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=Path("data/training/intent"))
    parser.add_argument("--model", choices=("logistic", "gru", "both"), default="logistic")
    parser.add_argument("--features", choices=FEATURE_SETS, default="full",
                        help="Use exported predictor fields or the four-feature baseline")
    parser.add_argument("--horizon", type=float, default=1.0, help="Seconds before the event")
    parser.add_argument("--window", type=float, default=0.5, help="Seconds of observed motion")
    parser.add_argument("--steps", type=int, default=6, help="Samples in each model input window")
    parser.add_argument("--max-gap", type=float, default=0.25, help="Maximum gap for motion derivatives, in seconds")
    parser.add_argument("--groups-csv", type=Path, help="Optional source_clip,group mapping")
    parser.add_argument("--holdout-group", help="Use one whole camera or layout group for testing")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Inspect data and split coverage without fitting a model")
    args = parser.parse_args()
    if not all(np.isfinite(v) and v > 0 for v in (args.horizon, args.window, args.max_gap)):
        parser.error("--horizon, --window and --max-gap must be positive and finite")
    if args.steps < 3 or args.epochs < 1:
        parser.error("--steps must be at least 3 and --epochs must be positive")

    clips, audit = load_clips(args.data, read_groups(args.groups_csv))
    splits = split_clips(clips, args.seed, args.holdout_group)
    datasets, coverage, feature_names = make_datasets(clips, splits, args, args.features)
    report = {
        "horizon_s": args.horizon, "window_s": args.window, "steps": args.steps,
        "max_gap_s": args.max_gap, "seed": args.seed, "split": coverage, "audit": audit,
        "grouping": "provided" if args.groups_csv else "recording_date", "feature_set": args.features,
        "feature_count": len(feature_names),
        "feature_order": [*feature_names, *(name + "_available" for name in feature_names)],
    }
    print(json.dumps({key: value for key, value in report.items() if key != "feature_order"}, indent=2), flush=True)
    if args.dry_run:
        return
    if any(len(set(labels)) != 2 for _, labels in datasets.values()):
        parser.error("Every split needs usable enter and pass windows. Check coverage or choose another horizon.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty --output directory for this run.")
    if args.model in ("gru", "both"):
        try:
            import torch  # Check before writing any model files.
        except ImportError:
            parser.error("Install PyTorch to train the GRU.")
    args.output.mkdir(parents=True, exist_ok=True)
    datasets, report["normalization"] = normalize(datasets)
    report["test_metrics"] = {}
    if args.model in ("logistic", "both"):
        probabilities = train_logistic(datasets, args.output, args.seed)
        report["test_metrics"]["logistic"] = evaluate(datasets["test"][1], probabilities)
    if args.model in ("gru", "both"):
        probabilities = train_gru(datasets, args.output, args)
        report["test_metrics"]["gru"] = evaluate(datasets["test"][1], probabilities)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
