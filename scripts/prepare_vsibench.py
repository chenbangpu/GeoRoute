"""Build the GeoRoute 32-view manifest from the pinned VSI-Bench release."""
import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import pyarrow.parquet as pq


def decode(video, folder):
    cap = cv2.VideoCapture(str(video))
    paths = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or total < 1:
            raise ValueError(f"Cannot decode {video}")
        count = min(32, total)
        indices = [round(i * (total - 1) / max(1, count - 1)) for i in range(count)]
        folder.mkdir(parents=True, exist_ok=True)
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            path = folder / f"{index:06d}.png"
            if not ok or not cv2.imwrite(str(path), frame):
                raise IOError(f"Cannot save frame {index} from {video}")
            paths.append(str(path.resolve()))
    finally:
        cap.release()
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", help="Prepare one scene for a pipeline check")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = []
    for name in ("test_debiased", "test_pruned"):
        rows.extend(pq.read_table(args.dataset / f"{name}.parquet").to_pylist())
    if len(rows) != 5130 or len({r["id"] for r in rows}) != 5130:
        raise ValueError("Expected the full 5,130-question release")
    if args.scene:
        rows = [r for r in rows if r["scene_name"] == args.scene]
    if not rows:
        raise ValueError("Scene not found")
    scenes = sorted({(r["dataset"], r["scene_name"]) for r in rows})
    media = {}
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        video = Path(tmp) / "scene.mp4"
        for dataset, scene in scenes:
            if dataset not in {"scannet", "scannetpp", "arkitscenes"} or not re.fullmatch(r"[\w.-]+", scene) or scene in {".",".."}:
                raise ValueError(f"Unexpected scene path: {dataset}/{scene}")
            with ZipFile(args.dataset / f"{dataset}.zip") as archive:
                with archive.open(f"{dataset}/{scene}.mp4") as src, video.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            media[dataset, scene] = decode(video, args.output / "frames" / dataset / scene)
        manifest = Path(tmp) / "manifest.jsonl"
        with manifest.open("w") as out:
            for r in sorted(rows, key=lambda r: int(r["id"])):
                options = r["options"] or []
                choices = {chr(65+i): re.sub(r"^[A-Z]\s*[.):]\s*", "", v) for i,v in enumerate(options)}
                row = dict(id=str(r["id"]), scene_id=r["scene_name"], question_type=r["question_type"],
                           question="These are frames of a video.\n"+r["question"], choices=choices,
                           instruction="Answer with the option's letter from the given choices directly." if choices else "Please answer the question using a single word or phrase.",
                           ground_truth=str(r["ground_truth"]), pruned=bool(r["pruned"]),
                           media=media[r["dataset"],r["scene_name"]])
                out.write(json.dumps(row, ensure_ascii=False)+"\n")
        manifest.replace(args.output / "manifest.jsonl")
    print(f"{len(rows)} questions, {len(scenes)} scenes: {args.output / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
