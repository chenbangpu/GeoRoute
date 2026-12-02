"""Shared chat formatting and completion-only supervision."""

import torch


def messages(row, instruction, answer=None):
    question = row["question"]
    if row.get("choices"):
        question += "\nOptions:\n" + "\n".join(
            f"{k}. {v}" for k, v in row["choices"].items()
        )
    if instruction:
        question += "\n" + instruction
    result = [
        {
            "role": "user",
            "content": [{"type": "image"} for _ in row["media"]]
            + [{"type": "text", "text": question}],
        }
    ]
    if answer is not None:
        result.append(
            {"role": "assistant", "content": [{"type": "text", "text": str(answer)}]}
        )
    return result


def completion_loss(model, inputs, reduction="token_mean"):
    inputs = dict(inputs)
    labels = inputs.pop("labels")
    positions = (labels[:, 1:] != -100).any(0).nonzero().flatten()
    output = model(**inputs, use_cache=False, logits_to_keep=positions)
    targets = labels[:, positions + 1]
    if reduction == "sample_mean":
        token_loss = torch.nn.functional.cross_entropy(
            output.logits.float().reshape(-1, output.logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape_as(targets)
        counts = (targets != -100).sum(-1)
        if not bool((counts > 0).all()):
            raise ValueError("Empty completion")
        loss = (token_loss.sum(-1) / counts).mean()
    elif reduction == "token_mean":
        loss = torch.nn.functional.cross_entropy(
            output.logits.float().reshape(-1, output.logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=-100,
        )
    else:
        raise ValueError(reduction)
    return loss, output


import re


def request_messages(row, instruction, answer=None):
    """Only question/options/layout enter the request; never labels or metadata.

    Explicit segments carry image *indices*, not paths or arbitrary chat roles.
    Media order must exactly match image occurrence order in the rendered prompt.
    """
    if "prompt_segments" in row:
        content = []
        seen = []
        for part in row["prompt_segments"]:
            if part.get("type") == "image" and set(part) == {"type", "index"}:
                seen.append(part["index"])
                content.append({"type": "image"})
            elif part.get("type") == "text" and set(part) == {"type", "text"}:
                content.append({"type": "text", "text": part["text"]})
            else:
                raise ValueError("Invalid explicit prompt segment")
        if seen != list(range(len(row["media"]))):
            raise ValueError(
                "Interleaved image occurrence order/count differs from media"
            )
    elif row.get("interleaved_image_refs"):
        content = []
        for part in re.split(r"(<image \d+>)", row["question"]):
            if re.fullmatch(r"<image \d+>", part):
                content.append({"type": "image"})
            elif part:
                content.append({"type": "text", "text": part})
        if sum(p["type"] == "image" for p in content) != len(row["media"]):
            raise ValueError("MMMU occurrence count mismatch")
        if row.get("choices") and not row.get("choices_in_question"):
            raise ValueError(
                "Interleaved choices must be included in the verified prompt"
            )
    else:
        question = row["question"]
        if row.get("choices") and not row.get("choices_in_question"):
            question += "\nOptions:\n" + "\n".join(
                f"{k}. {v}" for k, v in row["choices"].items()
            )
        content = [{"type": "image"} for _ in row["media"]] + [
            {"type": "text", "text": question}
        ]
    if instruction:
        # For the untouched legacy layout keep precisely the original text node.
        if "prompt_segments" not in row and not row.get("interleaved_image_refs"):
            content[-1]["text"] += "\n" + instruction
        else:
            content.append({"type": "text", "text": "\n" + instruction})
    result = [{"role": "user", "content": content}]
    if answer is not None:
        result.append(
            {"role": "assistant", "content": [{"type": "text", "text": str(answer)}]}
        )
    return result
