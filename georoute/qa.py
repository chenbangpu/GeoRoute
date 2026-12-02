"""Shared chat formatting and completion-only supervision."""

import torch


def messages(row, instruction, answer=None):
    question = row["question"]
    if row.get("choices") and not row.get("choices_in_question"):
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
