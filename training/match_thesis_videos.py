"""Build a source-video manifest from feature exports in a data folder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_source_videos(path: Path | None) -> set[tuple[str, str]] | None:
    if path is None:
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {
        (clip["source_label"], Path(clip["source_filename"]).stem)
        for clip in manifest["clips"]
    }


def build_manifest(data: Path, folders: list[str] | None = None) -> dict:
    """Build the existing manifest shape using feature metadata
    
    Args:
        data: Root directory to search for feature exports.
        folders: Optional top-level directory names to include.
    """
    clips = {}
    for export in sorted(data.rglob("*_features.json")):
        relative_export = export.relative_to(data)
        if folders is not None and relative_export.parts[0] not in folders:
            continue
        info = json.loads(export.read_text(encoding="utf-8"))["info"]
        clip_value = info.get("clip") or info.get("clip_video")
        source_path = Path(clip_value) if clip_value else Path(
            export.name.removesuffix("_features.json")
        )
        if not source_path.suffix and info.get("clip_video"):
            source_path = Path(info["clip_video"])
        stem = source_path.stem if source_path.suffix else source_path.name
        label = str(info["label"])
        filename = f"{stem}{source_path.suffix or '.mp4'}"
        clip = clips.setdefault((label, stem), {
            "source_label": label,
            "source_filename": filename,
            "source_logs": [],
            "feature_exports": [],
        })
        clip["feature_exports"].append(relative_export.as_posix())
    if not clips:
        raise ValueError(f"No feature exports found in {data}.")

    return {"clips": [clips[key] for key in sorted(clips)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="Folder containing feature exports")
    parser.add_argument("--output", type=Path, required=True, help="Path for the local match manifest")
    parser.add_argument("--folders", nargs="+", metavar="NAME",
                        help="Only use these folders under --data, e.g. --folders enter pass")
    args = parser.parse_args()
    if args.folders:
        wanted = set(args.folders)
        missing = wanted - {path.name for path in args.data.iterdir() if path.is_dir()}
        if missing:
            parser.error(f"Folders not found under {args.data}: {', '.join(sorted(missing))}")
    
    manifest = build_manifest(args.data, args.folders)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    clips = manifest["clips"]
    available = sum(bool(clip["feature_exports"]) for clip in clips)
    print(f"Matched {len(clips)} source videos. {available} have feature exports.")


if __name__ == "__main__":
    main()