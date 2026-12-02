"""Build sparse graphs, train GeoRoute, or evaluate a final checkpoint."""

import argparse
import json
import os
import random
from pathlib import Path

import torch
from transformers import AutoProcessor, Trainer, TrainingArguments, set_seed
from georoute import fsdp
from georoute.accumulation import use_trainer_mean_loss_normalization
from georoute.inputs import GraphCache, RouteCollator, load_teacher
from georoute.model import batch_graphs, load_georoute_model
from georoute.qa import completion_loss
from georoute.scoring import score_prediction, summarize


def cache_for(config, device, build=False):
    path = Path(config["vggt_weights"])
    stat = path.stat()
    identity = dict(
        path=str(path.resolve()),
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        source_revision=config["vggt_revision"],
    )
    teacher = load_teacher(config["vggt_source"], path, device) if build else None
    return GraphCache(
        config["graph_cache"],
        teacher,
        identity,
        config["graph"],
        device,
        require_cache_hits=not build,
        read_roots=config.get("graph_cache_read_roots", ()),
    )


def train(config, rows, cache, output, resume):
    world = int(os.getenv("WORLD_SIZE", 1))
    local = int(os.getenv("LOCAL_WORLD_SIZE", 1))
    micro, total = config["micro_batch"], config["total_batch"]
    if total % (world * micro):
        raise ValueError("total_batch must be divisible by WORLD_SIZE * micro_batch")
    set_seed(config["seed"])
    random.Random(config["seed"]).shuffle(rows)
    original = len(rows)
    rows.extend(rows[i % original] for i in range(-original % total))
    processor = AutoProcessor.from_pretrained(config["model"])
    model = load_georoute_model(
        config["model"],
        config["architecture"],
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).float()
    model.requires_grad_(True)
    dist = dict(
        backend="fsdp",
        nodes=world // local,
        processes_per_node=local,
        sharding="hybrid_shard" if world > local else "full_shard",
        transformer_layer_cls_to_wrap=["Qwen3VLVisionBlock", "Qwen3VLTextDecoderLayer"],
    )
    runtime = (
        fsdp.trainer_arguments(dist)
        if world > 1
        else dict(
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    )
    args = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=1,
        learning_rate=config["learning_rate"],
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=total // (world * micro),
        weight_decay=0.0,
        bf16=True,
        tf32=True,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        optim="adamw_torch_fused",
        remove_unused_columns=False,
        logging_steps=1,
        save_steps=100,
        save_total_limit=2,
        report_to=[],
        seed=config["seed"],
        **runtime,
    )

    class RouteTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            return torch.utils.data.SequentialSampler(rows)

        def training_step(self, model, inputs, num_items_in_batch=None):
            records = inputs.pop("_route_rows")
            graph = batch_graphs([cache.get(r) for r in records]).to(self.args.device)
            with self.accelerator.unwrap_model(model).georoute.graph_context(graph):
                return super().training_step(model, inputs, num_items_in_batch)

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            loss, out = completion_loss(model, inputs, reduction="sample_mean")
            return (loss, out) if return_outputs else loss

    trainer = RouteTrainer(
        model=model,
        args=args,
        train_dataset=rows,
        data_collator=RouteCollator(processor),
    )
    if world > 1:
        fsdp.configure_trainer(trainer, dist)
    trainer.model_accepts_loss_kwargs = False
    use_trainer_mean_loss_normalization(trainer)
    trainer.train(resume_from_checkpoint=True if resume else None)
    fsdp.export_trainer_model(trainer, output / "final")
    if trainer.is_world_process_zero():
        processor.save_pretrained(output / "final")


@torch.inference_mode()
def evaluate(args, rows, cache, device):
    model = (
        load_georoute_model(
            args.checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    collate = RouteCollator(
        AutoProcessor.from_pretrained(args.checkpoint), training=False
    )
    args.output.mkdir(parents=True, exist_ok=True)
    scores = []
    with (args.output / "predictions.jsonl").open("x") as stream:
        for row in rows:
            request = dict(
                row,
                instruction=row.get("instruction", "")
                + "\nReturn the final answer inside <answer>...</answer>.",
            )
            batch = collate([request])
            batch.pop("_route_rows")
            with (
                model.georoute.graph_context(cache.get(row).to(device)),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                ids = model.generate(
                    **{k: v.to(device) for k, v in batch.items()},
                    do_sample=False,
                    max_new_tokens=512,
                    use_cache=True,
                )[0, batch["input_ids"].shape[1] :]
            response = collate.processor.decode(ids, skip_special_tokens=True)
            eos = model.generation_config.eos_token_id
            truncated = len(ids) == 512 and int(ids[-1]) not in (
                [eos] if isinstance(eos, int) else eos or []
            )
            score = score_prediction(
                dict(row, ground_truth=row.get("ground_truth", row.get("answer"))),
                response,
                args.benchmark,
                truncated,
            )
            scores.append(score)
            stream.write(json.dumps(score, ensure_ascii=False) + "\n")
            stream.flush()
    result = summarize(scores, args.benchmark)
    (args.output / "scores.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["cache", "train", "eval"])
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("work/train"))
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--benchmark", choices=["vsibench", "revsi"], default="vsibench"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    with args.manifest.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Supply a nonempty manifest with unique question IDs")
    for row in rows:
        if not 1 <= len(row["media"]) <= 32:
            raise ValueError("Expected 1–32 ordered images per example")
        if args.stage == "eval" and (
            "question_type" not in row or not ("ground_truth" in row or "answer" in row)
        ):
            raise ValueError("Evaluation needs question_type and ground_truth")
    if args.stage == "eval" and not args.checkpoint:
        parser.error("eval requires --checkpoint")
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    cache = cache_for(config, device, build=args.stage == "cache")
    if args.stage == "cache":
        groups = list(dict.fromkeys(tuple(r["media"]) for r in rows))
        rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
        for group in groups[rank::world]:
            cache.get(dict(media=list(group)))
        print(f"Rank {rank} cached {len(groups[rank::world])} media groups")
    elif args.stage == "train":
        if args.output.exists() and any(args.output.iterdir()) and not args.resume:
            raise ValueError("Choose a fresh output directory or pass --resume")
        train(config, rows, cache, args.output, args.resume)
    else:
        evaluate(args, rows, cache, device)


if __name__ == "__main__":
    main()
