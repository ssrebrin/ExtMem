import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DIR = BASE_DIR / "results" / "criminal_code" / "vector"
BM25_DIR = BASE_DIR / "results" / "criminal_code" / "bm25"
OUTPUT_DIR = BASE_DIR / "results" / "criminal_code" / "comparison"
K_VALUES = (1, 3, 5)


def parse_ids(value: str | None, source: str) -> list[str]:
    value = (value or "").strip()
    if not value:
        return []

    if value.startswith("["):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"{source}: некорректный JSON со списком статей") from error
        if not isinstance(parsed, list):
            raise ValueError(f"{source}: ожидался JSON-массив статей")
        return [str(item) for item in parsed]

    return [item.strip() for item in value.split("|") if item.strip()]


def load_results(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {
            "query_id",
            "query",
            "type",
            "expected_articles",
            "retrieved_articles",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: отсутствуют столбцы {sorted(missing)}")

        rows: dict[str, dict[str, Any]] = {}
        for line_number, row in enumerate(reader, start=2):
            query_id = (row.get("query_id") or "").strip()
            if not query_id:
                raise ValueError(f"{path}:{line_number}: пустой query_id")
            if query_id in rows:
                raise ValueError(f"{path}:{line_number}: повторяется query_id {query_id}")

            latency_value = (row.get("latency_ms") or "").strip()
            try:
                latency_ms = float(latency_value) if latency_value else None
            except ValueError as error:
                raise ValueError(
                    f"{path}:{line_number}: некорректная latency_ms {latency_value!r}"
                ) from error

            rows[query_id] = {
                "query": (row.get("query") or "").strip(),
                "query_type": (row.get("type") or "").strip(),
                "expected_ids": parse_ids(
                    row.get("expected_articles"), f"{path}:{line_number}: expected_articles"
                ),
                "retrieved_ids": parse_ids(
                    row.get("retrieved_articles"), f"{path}:{line_number}: retrieved_articles"
                ),
                "latency_ms": latency_ms,
            }

        return rows


def reciprocal_rank(retrieved: list[str], expected: set[str]) -> float:
    for rank, article_id in enumerate(retrieved, start=1):
        if article_id in expected:
            return 1.0 / rank
    return 0.0


def score_query(row: dict[str, Any]) -> dict[str, Any]:
    expected = set(row["expected_ids"])
    retrieved = row["retrieved_ids"]

    result: dict[str, Any] = {
        "query_type": row["query_type"],
        "expected_count": len(expected),
        "retrieved_ids": json.dumps(retrieved, ensure_ascii=False),
        "expected_ids": json.dumps(sorted(expected), ensure_ascii=False),
        "mrr": reciprocal_rank(retrieved, expected) if expected else None,
    }
    for k in K_VALUES:
        if expected:
            found = len(set(retrieved[:k]) & expected)
            result[f"recall_at_{k}"] = found / len(expected)
            result[f"hit_at_{k}"] = int(found > 0)
        else:
            result[f"recall_at_{k}"] = None
            result[f"hit_at_{k}"] = None
    return result


def mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def summarize(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    scored = [row for row in rows.values() if row["expected_ids"]]
    scored_metrics = [score_query(row) for row in scored]
    result: dict[str, Any] = {
        "queries_total": len(rows),
        "queries_with_relevant_articles": len(scored),
        "queries_without_relevant_articles": len(rows) - len(scored),
        "mrr": mean([item["mrr"] for item in scored_metrics]),
    }
    for k in K_VALUES:
        result[f"recall_at_{k}"] = mean(
            [item[f"recall_at_{k}"] for item in scored_metrics]
        )
        result[f"hit_at_{k}"] = mean(
            [item[f"hit_at_{k}"] for item in scored_metrics]
        )

    latencies = [
        row["latency_ms"]
        for row in rows.values()
        if row["latency_ms"] is not None
    ]
    result["latency_mean_ms"] = mean(latencies)
    result["latency_median_ms"] = statistics.median(latencies) if latencies else None
    return result


def validate_comparable(
    vector: dict[str, dict[str, Any]], bm25: dict[str, dict[str, Any]]
) -> None:
    vector_ids = set(vector)
    bm25_ids = set(bm25)
    if vector_ids != bm25_ids:
        raise ValueError(
            "Наборы query_id различаются. "
            f"Только в vector: {sorted(vector_ids - bm25_ids)}; "
            f"только в BM25: {sorted(bm25_ids - vector_ids)}"
        )

    for query_id in sorted(vector):
        vector_row = vector[query_id]
        bm25_row = bm25[query_id]
        if vector_row["query_type"] != bm25_row["query_type"]:
            raise ValueError(f"{query_id}: различается тип запроса")
        if vector_row["query"] != bm25_row["query"]:
            raise ValueError(f"{query_id}: различается текст запроса")
        if set(vector_row["expected_ids"]) != set(bm25_row["expected_ids"]):
            raise ValueError(f"{query_id}: различается gold-разметка")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_per_query(
    vector: dict[str, dict[str, Any]], bm25: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_query = []
    by_type: dict[str, list[dict[str, Any]]] = {}

    for query_id in sorted(vector):
        vector_row = vector[query_id]
        bm25_row = bm25[query_id]
        vector_score = score_query(vector_row)
        bm25_score = score_query(bm25_row)
        item = {
            "query_id": query_id,
            "query_type": vector_row["query_type"],
            "query": vector_row["query"],
            "expected_ids": json.dumps(
                sorted(set(vector_row["expected_ids"])), ensure_ascii=False
            ),
            "vector_top5": vector_score["retrieved_ids"],
            "bm25_top5": bm25_score["retrieved_ids"],
            "vector_mrr": vector_score["mrr"],
            "bm25_mrr": bm25_score["mrr"],
            "vector_recall_at_5": vector_score["recall_at_5"],
            "bm25_recall_at_5": bm25_score["recall_at_5"],
            "vector_latency_ms": vector_row["latency_ms"],
            "bm25_latency_ms": bm25_row["latency_ms"],
        }
        per_query.append(item)
        if vector_row["expected_ids"]:
            by_type.setdefault(vector_row["query_type"], []).append(item)

    type_summary = []
    for query_type, items in sorted(by_type.items()):
        row: dict[str, Any] = {"query_type": query_type, "queries": len(items)}
        for method, results in (("vector", vector), ("bm25", bm25)):
            for metric in ("mrr", *(f"recall_at_{k}" for k in K_VALUES)):
                row[f"{method}_{metric}"] = mean(
                    [score_query(results[item["query_id"]])[metric] for item in items]
                )
        type_summary.append(row)

    return per_query, type_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Сравнение результатов поиска Qdrant (vector) и BM25."
    )
    parser.add_argument(
        "--vector-dir",
        type=Path,
        default=VECTOR_DIR,
        help="Каталог с per_query.csv для Qdrant/vector.",
    )
    parser.add_argument(
        "--bm25-dir",
        type=Path,
        default=BM25_DIR,
        help="Каталог с per_query.csv для BM25.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Каталог для файлов сравнения.",
    )
    args = parser.parse_args()

    vector = load_results(args.vector_dir / "per_query.csv")
    bm25 = load_results(args.bm25_dir / "per_query.csv")
    validate_comparable(vector, bm25)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "vector": summarize(vector),
        "bm25": summarize(bm25),
        "difference_vector_minus_bm25": {},
    }
    difference_metrics = (
        "mrr",
        *(f"recall_at_{k}" for k in K_VALUES),
        *(f"hit_at_{k}" for k in K_VALUES),
        "latency_mean_ms",
        "latency_median_ms",
    )
    for metric in difference_metrics:
        vector_value = summary["vector"][metric]
        bm25_value = summary["bm25"][metric]
        summary["difference_vector_minus_bm25"][metric] = (
            vector_value - bm25_value
            if vector_value is not None and bm25_value is not None
            else None
        )

    per_query, type_summary = build_per_query(vector, bm25)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_csv(args.output_dir / "per_query.csv", per_query)
    write_csv(args.output_dir / "by_type.csv", type_summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nРезультаты сохранены в {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
