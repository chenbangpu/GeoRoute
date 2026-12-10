"""Draw a reproducible sample of directed VGGT edges from a cached media group."""
import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from georoute.inputs import canvas
from georoute.model import patch_layout
from run import cache_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--id", required=True, help="Question ID from the manifest")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    with args.manifest.open() as stream:
        row = next((r for r in map(json.loads, stream) if str(r["id"]) == args.id), None)
    if row is None:
        parser.error("Question ID not present in the manifest")
    graph = cache_for(config, "cpu").get(row)
    if not len(graph.src):
        parser.error("This group has no retained cross-view edges")
    # Choose the ordered view pair with the most edges; break ties by view order.
    count = len(row["media"])
    pairs = graph.frame_ids[graph.src] * count + graph.frame_ids[graph.dst]
    pair = int(pairs.bincount().argmax())
    left, right = divmod(pair, count)
    edges = (pairs == pair).nonzero().flatten().tolist()
    selected = random.Random(3407).sample(edges, min(16, len(edges)))
    side = config["graph"]["side"]
    centers = patch_layout([(side // 16, side // 16)] * count)["centers"]
    sheet = Image.new("RGB", (side * 2 + 16, side), "white")
    sheet.paste(canvas(row["media"][left], side)[0], (0, 0))
    sheet.paste(canvas(row["media"][right], side)[0], (side + 16, 0))
    draw = ImageDraw.Draw(sheet)
    colors = ("#ffcd55", "#53f4dc", "#ff84b2", "#99c9ff")
    for i, edge in enumerate(selected):
        x, y = centers[graph.src[edge]].tolist()
        u, v = centers[graph.dst[edge]].tolist()
        u += side + 16
        color = colors[i % len(colors)]
        draw.line((x, y, u, v), fill=color, width=2)
        for a, b in [(x, y), (u, v)]:
            draw.ellipse((a - 3, b - 3, a + 3, b + 3), fill=color, outline="black")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    print(f"Views {left+1} → {right+1}: drew {len(selected)} of {len(edges)} directed edges")


if __name__ == "__main__":
    main()
