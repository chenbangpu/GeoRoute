"""Download evaluation files for one of the seven GeoRoute benchmarks."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


# Pin revisions and omit alternate frame counts and duplicate file formats.
DATASETS = {
    "vsibench": (
        "nyu-visionx/VSI-Bench",
        "bdcadb3fea447621a828a24911801faba3587c12",
        ["*.zip", "test_debiased.parquet", "test_pruned.parquet"],
    ),
    "revsi": (
        "3dlg-hcvc/ReVSI",
        "e80b1cde454ab7e2783eff96277038e29e2b2dca",
        ["32_frame/*.parquet", "metadata/sampled_video_frame_idx.json", "video.zip"],
    ),
    "vsti": (
        "Journey9ni/vstibench",
        "0903eb0b0c9d03da730d43503c48302a1f3b412d",
        ["test.json", "ScanNet.tar.gz"],
    ),
    "mmsi": (
        "RunsenXu/MMSI-Bench",
        "ec7c92bfaf7728fcca1d61e3e224e190af309436",
        ["MMSI_Bench.parquet"],
    ),
    "mindcube_tiny": (
        "MLL-Lab/MindCube",
        "9c941b46a6bd65b6914669ef7a579948fc9c8467",
        ["data.zip"],
    ),
    "viewspatial": (
        "lidingm/ViewSpatial-Bench",
        "95d9ea3a94da7190bd19d2539ff661f93dba21dd",
        ["ViewSpatial-Bench.json", "*.zip"],
    ),
    "sparbench": (
        "jasonzhango/SPAR-Bench",
        "ee122877c25c8bb08539b07e06d872152c9968f1",
        ["data/test-*.parquet"],
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=DATASETS)
    parser.add_argument("--output", type=Path, help="Override the dataset directory")
    args = parser.parse_args()
    repo, revision, patterns = DATASETS[args.benchmark]
    folder = args.output or Path("assets") / args.benchmark
    snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        revision=revision,
        allow_patterns=patterns,
        local_dir=folder,
    )
    for pattern in patterns:
        if not any(folder.glob(pattern)):
            raise FileNotFoundError(f"No files matching {pattern} in {folder}")
    print(f"{args.benchmark}: {folder}")


if __name__ == "__main__":
    main()
