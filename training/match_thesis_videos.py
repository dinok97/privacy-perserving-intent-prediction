"""Match feature exports to the source videos recorded in the pipeline logs of any data folder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


MASTERDATA_FOLDERS = {"masterdata_enter": "enter", "masterdata_pass": "pass"}
INPUT_LINE = re.compile(r"\|\s*pipeline\s*\|\s*input:\s+(?P<path>.+?)\s*$", re.IGNORECASE)
VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".m4v")
TRACK_SUFFIX = re.compile(r"(_(?:enter|pass|exit))_\d+$")
# the fisheye step tracks <video>_undistorted.mp4, so the exports carry that name; the logs list the original video
UNDISTORTED = re.compile(r"_undistorted(?=$|_(?:enter|pass|exit)_\d+$)")


def source_video_key(folder: str, clip_stem: str) -> tuple[str, str]:
    """Use the source folder label and original stem, regardless of tracker label."""
    return MASTERDATA_FOLDERS.get(folder, folder), TRACK_SUFFIX.sub(r"\1", UNDISTORTED.sub("", clip_stem))


def find_logs(data: Path) -> list[Path]:
    """Every pipeline_*.log under `data`, in any folder that has a logs folder."""
    return sorted(data.rglob("pipeline_*.log"))


def log_label(data: Path, log: Path, video_path: str) -> str:
    """The folder the loader will see the exports in: <folder>/logs/x.log -> <folder>.

    A log directly in <data>/logs has no folder of its own, so the video's parent folder is used.
    """
    parts = log.relative_to(data).parts
    folder = parts[0] if len(parts) > 2 else re.split(r"[\\/]", video_path)[-2]
    return MASTERDATA_FOLDERS.get(folder, folder)


def read_source_videos(path: Path | None) -> set[tuple[str, str]] | None:
    if path is None:
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {
        (clip["source_label"], Path(clip["source_filename"]).stem)
        for clip in manifest["clips"]
    }


def build_manifest(data: Path, logs: list[Path]) -> dict:
    clips = {}
    for log in logs:
        with log.open(encoding="utf-8-sig") as stream:
            for line in stream:
                match = INPUT_LINE.search(line)
                if not match or not match["path"].lower().endswith(VIDEO_SUFFIXES):
                    continue
                video_path = match["path"]
                filename = re.split(r"[\\/]", video_path)[-1]
                label = log_label(data, log, video_path)
                clip = clips.setdefault((label, Path(filename).stem), {
                    "source_label": label,
                    "source_filename": filename,
                    "source_logs": set(),
                    "feature_exports": [],
                })
                clip["source_logs"].add(log.name)
    if not clips:
        raise ValueError(f"No video inputs found in pipeline logs under {data}.")

    for export in sorted(data.rglob("*_features.json")):
        info = json.loads(export.read_text(encoding="utf-8"))["info"]
        stem = Path(info.get("clip") or export.name).stem.removesuffix("_features")
        clip = clips.get(source_video_key(export.relative_to(data).parts[0], stem))
        if clip is not None:
            clip["feature_exports"].append(export.relative_to(data).as_posix())

    rows = []
    for key in sorted(clips):
        clip = clips[key]
        rows.append({**clip, "source_logs": sorted(clip["source_logs"])})
    return {"clips": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="Any folder with the exports, whose subfolders each have a logs/ folder (or a logs/ folder of its own)")
    parser.add_argument("--output", type=Path, required=True, help="Path for the local match manifest")
    parser.add_argument("--log", type=Path, action="append", help="Source log to use (repeatable)")
    parser.add_argument("--folders", nargs="+", metavar="NAME",
                        help="Only use these folders under --data, e.g. --folders enter pass (default: every folder with logs)")
    args = parser.parse_args()
    logs = args.log or find_logs(args.data)
    if args.folders:
        wanted = set(args.folders)
        missing = wanted - {path.name for path in args.data.iterdir() if path.is_dir()}
        if missing:
            parser.error(f"Folders not found under {args.data}: {', '.join(sorted(missing))}")
        logs = [log for log in logs if log.relative_to(args.data).parts[0] in wanted]
    if not logs:
        parser.error(f"No pipeline_*.log files found under {args.data}")
    manifest = build_manifest(args.data, logs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    clips = manifest["clips"]
    available = sum(bool(clip["feature_exports"]) for clip in clips)
    print(f"Matched {len(clips)} source videos. {available} have feature exports.")


if __name__ == "__main__":
    main()