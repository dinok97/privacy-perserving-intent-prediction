"""Score trained models on the shared test set at every prediction horizon.

Train one model set per horizon first (the same way Jesper trained one per time-to-event):

    for h in 0.5 1.0 1.5 2.0 2.5; do
        python training/train_intent.py --horizon $h --output runs/h$h --source-manifest <manifest> ...
    done
    python training/test_horizons.py --runs runs --source-manifest <manifest> ...

Everything that defines the data (--data, --source-manifest, --groups-csv, --holdout-group) must be the
same as in training. Window, steps, max gap and seed are read from each run's summary.json. The test
windows, feature encoding and normalisation are rebuilt from the data and checked against summary.json,
so a wrong data version fails loudly. The table also prints a test-set id: if the teammates' ids match,
everybody was scored on the same test clips.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import train_intent as ti


def horizon_dirs(runs, wanted):
    found = {}
    for folder in sorted(runs.glob("h*")):
        try:
            found[float(folder.name[1:])] = folder
        except ValueError:
            continue
    if wanted is not None:
        missing = [h for h in wanted if h not in found]
        if missing:
            raise SystemExit(f"No run folder h<horizon> in {runs} for horizons {missing}")
        found = {h: found[h] for h in wanted}
    if not found:
        raise SystemExit(f"No h<horizon> folders in {runs}. Train with --output {runs}/h<horizon>.")
    return found


def predict(model, run, datasets, device):
    """Probability of 'enter' for every test window, from the model saved in `run`."""
    test_x = datasets["test"][0]
    if model == "logistic":
        import joblib
        return joblib.load(run / "logistic.joblib").predict_proba(ti.aggregate(test_x))[:, 1]
    import torch
    checkpoint = torch.load(run / f"{model}.pt", map_location=device)
    if checkpoint["hidden_size"] != ti.HIDDEN:
        raise SystemExit(f"{run / (model + '.pt')} was trained with hidden size {checkpoint['hidden_size']} "
                         f"but train_intent.py now has HIDDEN = {ti.HIDDEN}.")
    builders = {"gru": ti.build_gru, "lstm": ti.build_lstm, "cnn": ti.build_cnn}
    network = builders[model](checkpoint["input_size"]).to(device)
    network.load_state_dict(checkpoint["state_dict"])
    network.eval()
    with torch.no_grad():
        return network(torch.from_numpy(test_x).to(device)).sigmoid().cpu().numpy()


def score(labels, probabilities):
    from sklearn.metrics import precision_score, recall_score
    metrics = ti.evaluate(labels, probabilities)
    predicted = probabilities >= 0.5
    metrics["precision"] = precision_score(labels, predicted, zero_division=0)
    metrics["recall"] = recall_score(labels, predicted, zero_division=0)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True, help="Folder with one h<horizon>/<feature set>/ per horizon")
    parser.add_argument("--data", type=Path, default=ti.DEFAULT_DATA)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--groups-csv", type=Path)
    parser.add_argument("--holdout-group")
    parser.add_argument("--horizons", help="Comma-separated, e.g. 0.5,1.0,2.5 (default: every h* folder in --runs)")
    parser.add_argument("--model", type=ti.argument(ti.parse_models), default=ti.MODEL_NAMES, metavar="MODELS")
    parser.add_argument("--features", type=ti.argument(ti.parse_feature_sets), default=ti.FEATURE_SETS,
                        metavar="SETS")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("results"),
                        help="Folder for the results, one <model>_test_results.csv per model (default: result)")
    args = parser.parse_args()
    wanted = None if args.horizons is None else [float(v) for v in args.horizons.split(",")]
    runs = horizon_dirs(args.runs, wanted)

    first = json.loads((next(iter(runs.values())) / args.features[0] / "summary.json").read_text())
    seed = first["seed"]
    tiers = tuple(dict.fromkeys(("F0", *(v for v in args.features if v in ti.TIERS))))
    clips, _ = ti.load_clips(args.data, ti.read_groups(args.groups_csv),
                             source_videos=ti.read_source_videos(args.source_manifest), tiers=tiers)
    splits = ti.split_clips(clips, ti.SPLIT_SEED, args.holdout_group)

    rows = []
    for horizon, folder in runs.items():
        for variant in args.features:
            run = folder / variant
            summary_path = run / "summary.json"
            if not summary_path.is_file():
                print(f"skip h{horizon:g}/{variant}: no summary.json")
                continue
            summary = json.loads(summary_path.read_text())
            if (summary["seed"] != seed or summary.get("split_seed", ti.SPLIT_SEED) != ti.SPLIT_SEED
                    or summary["horizon_s"] != horizon):
                raise SystemExit(f"{summary_path} has seed/horizon that do not match the other runs.")
            settings = SimpleNamespace(horizon=horizon, window=summary["window_s"], steps=summary["steps"],
                                       max_gap=summary["max_gap_s"], seed=seed,
                                       include_3d=summary.get("include_3d", False))
            datasets, coverage, names = ti.make_datasets(clips, splits, settings, variant)
            if coverage != summary["split"] or [*names, *(n + "_available" for n in names)] != summary["feature_order"]:
                raise SystemExit(f"{run}: the data or split differs from training (coverage or features changed). "
                                 "Use the same --data, --source-manifest, --groups-csv and --holdout-group.")
            datasets, normalization = ti.normalize(datasets)
            if not np.allclose(normalization["mean"], summary["normalization"]["mean"], atol=1e-5):
                raise SystemExit(f"{run}: the training data differs from the data used for training.")
            kept = sorted(str(clips[i].source_video or clips[i].feature_path.name) for i in splits["test"]
                          if ti.sample_window(clips[i], horizon, settings.window, settings.steps,
                                              settings.max_gap) is not None)
            test_id = hashlib.sha256("\n".join(kept).encode()).hexdigest()[:10]
            labels = datasets["test"][1]
            for model in args.model:
                if not any((run / name).is_file() for name in (f"{model}.pt", f"{model}.joblib")):
                    continue
                metrics = score(labels, predict(model, run, datasets, args.device))
                rows.append({"horizon_s": horizon, "feature_set": variant, "model": model,
                             "test_tracks": len(labels), "test_enter": int(labels.sum()),
                             "test_pass": int((labels == 0).sum()), "test_set_id": test_id,
                             **{k: round(float(metrics[k]), 4) for k in
                                ("balanced_accuracy", "roc_auc", "f1_enter", "precision", "recall")}})
                print(f"h{horizon:g} {variant:<6} {model:<8} bal.acc {metrics['balanced_accuracy']:.3f}  "
                      f"AUC {metrics['roc_auc']:.3f}  F1(enter) {metrics['f1_enter']:.3f}  "
                      f"n={len(labels)}  test_set_id={test_id}", flush=True)

    if not rows:
        raise SystemExit("No trained models found to score.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for model in dict.fromkeys(row["model"] for row in rows):
        output = args.output_dir / f"{model}_test_results.csv"
        with output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(row for row in rows if row["model"] == model)
        print("Wrote", output)


if __name__ == "__main__":
    main()