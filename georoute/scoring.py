import numpy as np
from .answer_extraction import extract_answer, VERSION
from .revsi_scoring import score_row, aggregate


def metric_row(row, response, benchmark):
    if benchmark == "revsi":
        return score_row(row, response)
    if benchmark != "vsibench":
        raise ValueError(benchmark)
    mapped = dict(row)
    if mapped["question_type"] == "object_counting":
        mapped["question_type"] = "object_counting_single"
    if mapped["question_type"] == "room_size_estimation":
        mapped["question_type"] = "room_size_estimation_single"
    return score_row(mapped, response)


def metric_aggregate(rows, benchmark):
    if benchmark == "revsi":
        return aggregate(rows)
    grouped = {}
    for r in rows:
        grouped.setdefault(r["question_type"], []).append(r["acc"])
    scores = {k: float(np.mean(v)) for k, v in grouped.items()}
    names = [
        "object_rel_direction_easy",
        "object_rel_direction_medium",
        "object_rel_direction_hard",
    ]
    values = [scores.pop(k) for k in names if k in scores]
    if values:
        scores["object_rel_direction"] = float(np.mean(values))
    return {
        "overall_acc": float(np.mean(list(scores.values()))) if scores else 0.0,
        "subscores": scores,
        "count": len(rows),
    }


def score_prediction(row, response, benchmark, truncated=False):
    parsed = extract_answer(response, choices=row.get("choices"), truncated=truncated)
    return {
        "id": row["id"],
        "question_type": row["question_type"],
        "response": response,
        "extraction": parsed,
        "strict_acc": metric_row(row, response, benchmark),
        "extracted_acc": metric_row(row, parsed["answer"], benchmark)
        if parsed["answer"] is not None
        else 0.0,
        "pruned": row.get("pruned"),
        "training_scene_overlap": row.get("training_scene_overlap", False),
    }


def summarize(predictions, benchmark):
    report = {
        "count": len(predictions),
        "extractor": VERSION,
        "score_scale": "0..100",
        "parse_rate": sum(x["extraction"]["status"] == "ok" for x in predictions)
        / len(predictions),
        "truncation_rate": sum(x["extraction"]["truncated"] for x in predictions)
        / len(predictions),
    }
    for mode in ("strict", "extracted"):
        scored = [
            {"question_type": x["question_type"], "acc": x[mode + "_acc"]}
            for x in predictions
        ]
        result = metric_aggregate(scored, benchmark)
        report[mode] = {
            "overall_score": 100 * result["overall_acc"],
            "subscores": {k: 100 * v for k, v in result["subscores"].items()},
        }
    return report
