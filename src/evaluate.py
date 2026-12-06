from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from collect import COLLECTION_NAME, MODEL_NAME
from database import create_database_adapter, default_database_url
from search import find_articles
from project_paths import RESULTS_DIR as PROJECT_RESULTS_DIR
from retrieval_datasets.criminal_code import QUERIES_PATH, load_queries


RESULTS_DIR = PROJECT_RESULTS_DIR / "criminal_code" / "latest"
K_VALUES = [1, 3, 5]


def reciprocal_rank(retrieved: list[str], expected: list[str]) -> float:
    relevant = set(expected)
    for rank, article_number in enumerate(retrieved, start=1):
        if article_number in relevant:
            return 1.0 / rank
    return 0.0


def recall_at_k(retrieved: list[str], expected: list[str], k: int) -> float:
    relevant = set(expected)
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate semantic search for Russian Criminal Code articles."
    )
    parser.add_argument("--queries", type=Path, default=QUERIES_PATH, help="Benchmark JSON file.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="Directory for CSV and JSON output.")
    parser.add_argument("--backend", default="qdrant", help="Database adapter to use.")
    parser.add_argument(
        "--db-url",
        "--qdrant-url",
        dest="db_url",
        help="Database connection (Qdrant URL or SQLite file path; defaults by backend).",
    )
    args = parser.parse_args()

    queries = load_queries(args.queries)
    database_url = args.db_url or default_database_url(args.backend)
    database = create_database_adapter(args.backend, database_url, COLLECTION_NAME)
    try:
        if not database.dataset_exists():
            raise RuntimeError(
                f"Dataset '{COLLECTION_NAME}' does not exist. Run python run.py collect first."
            )

        model = None
        if database.requires_embeddings:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(MODEL_NAME)
        rows = []
        for item in queries:
            expected = [str(number) for number in item["expected_articles"]]
            matches = find_articles(
                item["query"],
                model,
                database,
                limit=max(K_VALUES),
            )
            retrieved = [match.article_number for match in matches]
            scored = bool(expected)

            row = {
                "query_id": item["id"],
                "query": item["query"],
                "type": item["type"],
                "expected_articles": "|".join(expected),
                "retrieved_articles": "|".join(retrieved),
                "first_relevant_rank": next(
                    (
                        rank
                        for rank, number in enumerate(retrieved, start=1)
                        if number in set(expected)
                    ),
                    None,
                ),
                "mrr": reciprocal_rank(retrieved, expected) if scored else "",
                "scored": scored,
            }
            for k in K_VALUES:
                row[f"recall_at_{k}"] = recall_at_k(retrieved, expected, k) if scored else ""
            rows.append(row)

        args.results_dir.mkdir(parents=True, exist_ok=True)
        per_query_path = args.results_dir / "per_query.csv"
        with per_query_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        scored_rows = [row for row in rows if row["scored"]]
        summary: dict[str, Any] = {
            "queries_total": len(rows),
            "queries_with_relevant_articles": len(scored_rows),
            "queries_unscored": len(rows) - len(scored_rows),
        }
        if scored_rows:
            summary["mrr"] = sum(row["mrr"] for row in scored_rows) / len(scored_rows)
            for k in K_VALUES:
                key = f"recall_at_{k}"
                summary[key] = sum(row[key] for row in scored_rows) / len(scored_rows)

        # Group metrics by query type
        type_metrics: dict[str, dict[str, Any]] = {}
        for row in rows:
            qtype = row["type"]
            if qtype not in type_metrics:
                type_metrics[qtype] = {"total": 0, "scored": 0, "mrr_sum": 0.0, "recall_sums": {k: 0.0 for k in K_VALUES}}
            type_metrics[qtype]["total"] += 1
            if row["scored"]:
                type_metrics[qtype]["scored"] += 1
                type_metrics[qtype]["mrr_sum"] += row["mrr"]
                for k in K_VALUES:
                    type_metrics[qtype]["recall_sums"][k] += row[f"recall_at_{k}"]

        # Calculate averages per type
        for qtype, metrics in type_metrics.items():
            if metrics["scored"] > 0:
                metrics["mrr"] = metrics["mrr_sum"] / metrics["scored"]
                for k in K_VALUES:
                    metrics[f"recall_at_{k}"] = metrics["recall_sums"][k] / metrics["scored"]
            else:
                metrics["mrr"] = 0.0
                for k in K_VALUES:
                    metrics[f"recall_at_{k}"] = 0.0
            # Remove intermediate sums
            del metrics["mrr_sum"]
            del metrics["recall_sums"]

        summary["by_type"] = type_metrics

        summary_path = args.results_dir / "summary.json"
        with summary_path.open("w", encoding="utf-8") as file:
            json.dump(summary, file, ensure_ascii=False, indent=2)

        print("\n=== Общие метрики ===")
        for name, value in summary.items():
            if name != "by_type":
                print(f"{name}: {value:.4f}" if isinstance(value, float) else f"{name}: {value}")

        print("\n=== Метрики по типам запросов ===")
        for qtype, metrics in type_metrics.items():
            print(f"\nТип: {qtype}")
            print(f"  Всего запросов: {metrics['total']}")
            print(f"  С оценкой: {metrics['scored']}")
            if metrics["scored"] > 0:
                print(f"  MRR: {metrics['mrr']:.4f}")
                for k in K_VALUES:
                    print(f"  Recall@{k}: {metrics[f'recall_at_{k}']:.4f}")

        print(f"\nПодробные результаты: {per_query_path}")
        print(f"Сводка: {summary_path}")
    finally:
        database.close()


if __name__ == "__main__":
    main()
