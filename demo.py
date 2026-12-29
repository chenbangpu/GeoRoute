"""Ask GeoRoute a question about a pair of ordered images."""

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images",
        type=Path,
        nargs=2,
        metavar=("FIRST", "SECOND"),
        help="Two views of the same scene. Defaults to VGGT's kitchen example.",
    )
    parser.add_argument(
        "--question",
        default="Which view shows more of the rear of the yellow bulldozer, the first or the second?",
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("work/pretrained"))
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("Please provide a nonempty question.")
    if not 1 <= args.max_new_tokens <= 512:
        parser.error("--max-new-tokens must be between 1 and 512.")
    if not args.config.is_file():
        parser.error("Run from the GeoRoute repository root or specify --config.")
    config = json.loads(args.config.read_text())
    vggt = Path(config["vggt_source"])
    if not args.images:
        kitchen = vggt / "examples/kitchen/images"
        args.images = [kitchen / "00.png", kitchen / "08.png"]
    required = [
        *args.images,
        vggt / "vggt/models/vggt.py",
        Path(config["vggt_weights"]),
        args.checkpoint / "config.json",
        args.checkpoint / "tokenizer.json",
    ]
    for path in required:
        if not path.is_file():
            parser.error(f"Missing {path}. See Quickstart in README.md.")
    if args.images[0].samefile(args.images[1]):
        parser.error("Choose two distinct views.")
    return args, config


def main():
    args, config = parse_args()
    import torch
    from transformers import AutoProcessor
    from georoute.inputs import RouteCollator, build_view_graph, load_teacher
    from georoute.model import load_georoute_model

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("The demo requires an NVIDIA GPU with BF16 support.")
    device = torch.device("cuda")
    processor = AutoProcessor.from_pretrained(args.checkpoint)
    collate = RouteCollator(processor, training=False)
    request = {
        "media": args.images,
        "question": args.question,
        "instruction": "Return the final answer inside <answer>...</answer>.",
    }
    batch = collate([request])
    batch.pop("_route_rows")

    # Release the tracker before loading the language model.
    teacher = load_teacher(config["vggt_source"], config["vggt_weights"], device)
    graph = build_view_graph(args.images, teacher, config["graph"], device)
    del teacher
    torch.cuda.empty_cache()

    model = (
        load_georoute_model(
            args.checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    inputs = {key: tensor.to(device) for key, tensor in batch.items()}
    with (
        torch.inference_mode(),
        model.georoute.graph_context(graph.to(device)),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        tokens = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            use_cache=True,
        )
    answer_ids = tokens[0, inputs["input_ids"].shape[1] :]
    response = processor.decode(answer_ids, skip_special_tokens=True)
    result = {
        "images": [str(path) for path in args.images],
        "question": args.question,
        "edges": graph.src.numel(),
        "response": response,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
