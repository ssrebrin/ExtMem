from __future__ import annotations

import random
import re
from statistics import mean


def normalize(text: str) -> str:
    text = re.sub(r"[^\w\s]", " ", text.casefold().replace("ё", "е"))
    return " ".join(text.split())


def unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def retrieval_metrics(retrieved: list[str], gold_sets: list[list[str]], ks=(1, 3, 5)) -> dict:
    retrieved = unique(retrieved)
    if not gold_sets:
        return {"mrr": None, **{f"recall_at_{k}": None for k in ks},
                **{f"precision_at_{k}": None for k in ks}, "evidence_complete": None}
    candidates = [set(gold) for gold in gold_sets]
    relevant = set.union(*candidates)
    rank = next((i for i, item in enumerate(retrieved, 1) if item in relevant), None)
    result = {"mrr": 1 / rank if rank else 0.0,
              "evidence_complete": any(gold <= set(retrieved) for gold in candidates)}
    for k in ks:
        top = set(retrieved[:k])
        result[f"recall_at_{k}"] = max(len(top & gold) / len(gold) for gold in candidates)
        result[f"precision_at_{k}"] = len(top & relevant) / k
    return result


def context_evidence_recall(context_ids: list[str], evidence_sets: list[list[str]]) -> float | None:
    if not evidence_sets:
        return None
    context = set(context_ids)
    return max(len(context & set(gold)) / len(gold) for gold in evidence_sets)


def answer_metrics(answer: str, cited: list[str], context_ids: list[str], query: dict) -> dict:
    context = set(context_ids)
    citations = set(cited)
    correct = normalize(answer) in {normalize(a) for a in query["answers"]}
    gold_sets = [set(gold) for gold in query["evidence_sets"]]
    if not gold_sets:
        return {"answer_correct": correct, "evidence_recall": None, "citation_precision": None,
                "citation_recall": None, "citation_f1": None,
                "supported_answer_correct": correct and not citations,
                "invalid_citation_count": len(citations - context)}
    recall = context_evidence_recall(context_ids, query["evidence_sets"])
    relevant = set.union(*gold_sets)
    # Invalid IDs remain in the denominator, unlike the historical Fact F1 implementation.
    precision = len(citations & context & relevant) / len(citations) if citations else 0.0
    citation_recall = max(len(citations & context & gold) / len(gold) for gold in gold_sets)
    f1 = 2 * precision * citation_recall / (precision + citation_recall) if precision + citation_recall else 0.0
    supported = any(gold <= citations & context for gold in gold_sets)
    return {"answer_correct": correct, "evidence_recall": recall,
            "citation_precision": precision, "citation_recall": citation_recall, "citation_f1": f1,
            "supported_answer_correct": correct and supported and not (citations - context),
            "invalid_citation_count": len(citations - context)}


def cluster_interval(rows: list[dict], field: str, iterations: int = 2000, seed: int = 42) -> list[float] | None:
    """Percentile bootstrap over service groups, preserving questions and time steps."""
    grouped: dict[str, list[float]] = {}
    for row in rows:
        if row.get(field) is not None:
            grouped.setdefault(row["group_id"], []).append(float(row[field]))
    if len(grouped) < 2:
        return None
    rng = random.Random(seed)
    groups = sorted(grouped)
    samples = []
    for _ in range(iterations):
        selected = [rng.choice(groups) for _ in groups]
        samples.append(mean(value for group in selected for value in grouped[group]))
    samples.sort()
    return [samples[int(0.025 * (iterations - 1))], samples[int(0.975 * (iterations - 1))]]


def paired_interval(left: list[dict], right: list[dict], field: str, iterations: int = 2000, seed: int = 42) -> list[float] | None:
    """Paired difference after averaging repetitions per query outside this function."""
    left_map = {row["query_id"]: row for row in left}
    right_map = {row["query_id"]: row for row in right}
    if len(left_map) != len(left) or len(right_map) != len(right) or left_map.keys() != right_map.keys():
        raise ValueError("Paired intervals require the same unique query IDs.")
    differences = []
    for query_id, a in left_map.items():
        b = right_map[query_id]
        if a["group_id"] != b["group_id"]:
            raise ValueError("Paired query groups differ.")
        if a.get(field) is not None and b.get(field) is not None:
            differences.append({"group_id": a["group_id"], "difference": float(a[field]) - float(b[field])})
    return cluster_interval(differences, "difference", iterations, seed)
