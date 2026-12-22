"""Prepare a fresh output folder and manifest for the 54 October 3D failures."""
import argparse
from collections import Counter
from functools import cache
from pathlib import Path
import shutil

from . import pipeline_geometry as geometry


def prepare(run_dir, original_manifest, retry_dir):
    summary = geometry.load(run_dir / 'pipeline_run.json')
    failures = [clip for clip in summary['failed_clips'] if clip['stage'] == '3d']
    completed = {Path(clip['features']).parent.name for clip in summary['clips']}
    if not summary['with_3d'] or len(failures) != 54 or len(completed) != 1252:
        raise ValueError('Use the original October phase-two output with 1,252 successes and 54 3D failures.')

    records = geometry.records_from_manifest(original_manifest)
    video_hash = cache(geometry.sha)
    by_workspace = {}
    for record in records:
        video, trajectory = record['video'], record['trajectory']
        # Use the same workspace name as run_pipeline.
        workspace = f'{video.stem}-{video_hash(video)[:10]}-{geometry.sha(trajectory)[:8]}'
        if workspace in by_workspace:
            raise ValueError(f'Duplicate clip workspace in the original manifest: {workspace}')
        by_workspace[workspace] = record
    if not completed.issubset(by_workspace):
        raise ValueError('The supplied manifest differs from the one used for the October phase-two run.')

    # Several track records can reference the same video. Match successful
    # workspaces first, then cross-check the failed track count per video.
    retry = [record for workspace, record in by_workspace.items() if workspace not in completed]
    expected = Counter(Path(clip['video']).resolve() for clip in failures)
    if len(retry) != 54 or Counter(record['video'].resolve() for record in retry) != expected:
        raise ValueError('The manifest and run summary did not identify exactly the 54 failed tracks.')

    placement = run_dir / 'placement'
    if not all((placement / name).is_file() for name in ('background.png', 'background.json', 'placement.json')):
        raise ValueError(f'The original October placement is incomplete: {placement}')
    if retry_dir.exists():
        raise ValueError(f'Choose a fresh retry output folder: {retry_dir}')
    shutil.copytree(placement, retry_dir / 'placement')
    retry_manifest = retry_dir / 'retry_manifest.json'
    geometry.save(retry_manifest, [
        {key: str(value) if isinstance(value, Path) else value for key, value in record.items()}
        for record in retry
    ])
    return retry_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original_run_dir', type=Path, help='Local October phase-two output with pipeline_run.json')
    parser.add_argument('original_processed_manifest', type=Path, help='The manifest used for the October phase-two run')
    parser.add_argument('retry_output_dir', type=Path, help='A new directory for the retry')
    args = parser.parse_args()
    try:
        manifest = prepare(args.original_run_dir, args.original_processed_manifest, args.retry_output_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'{error}\n')
    print(f'Prepared 54 failed tracks in {manifest}')


if __name__ == '__main__':
    main()
