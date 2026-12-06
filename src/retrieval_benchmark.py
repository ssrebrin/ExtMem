"""Run retrieval experiments with a configurable dataset, database and encoder."""
from __future__ import annotations

import argparse
import csv
import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from canonical_memory.metrics import retrieval_metrics
from database import (
    DatabaseAdapter,
    DatabaseConnectionError,
    DatabaseRecord,
    create_database_adapter,
    default_database_url,
    group_search_hits,
)
from project_paths import CONFIGS_DIR, RESULTS_DIR
from retrieval_datasets import DATASET_LOADERS
from retrieval_datasets.contracts import Query, RetrievalDataset

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


DEFAULT_CONFIG = CONFIGS_DIR / "benchmark.json"
UUID_NAMESPACE = uuid.UUID("0bc72b51-73cf-4337-9738-4ed1bfef4180")


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Benchmark config must be a JSON object: {path}")
    if "dataset_path" not in config:
        raise ValueError("Benchmark config requires 'dataset_path'.")

    dataset = config.setdefault("dataset", "membench")
    backend = config.setdefault("backend", "qdrant")
    if not isinstance(dataset, str) or dataset not in DATASET_LOADERS:
        available = ", ".join(sorted(DATASET_LOADERS))
        raise ValueError(f"Unknown dataset {dataset!r}. Available loaders: {available}.")
    if not isinstance(backend, str) or re.fullmatch(r"[a-z0-9_-]+", backend) is None:
        raise ValueError("Config field 'backend' must be a lowercase adapter name.")

    config_dir = path.resolve().parent
    for key in ("dataset_path", "queries_path", "results_dir"):
        if key in config:
            if not isinstance(config[key], str) or not config[key].strip():
                raise ValueError(f"Config field '{key}' must be a non-empty path.")
            config[key] = (config_dir / Path(config[key]).expanduser()).resolve()
    config.setdefault("results_dir", RESULTS_DIR / dataset)
    config.setdefault("scenario_name", "FirstAgent / Single-hop" if dataset == "membench" else dataset)
    config.setdefault(
        "scenario_directory",
        "01_firstagent_single_hop" if dataset == "membench" else f"01_{dataset}",
    )
    scenario_directory = config["scenario_directory"]
    if not isinstance(scenario_directory, str) or re.fullmatch(r"[A-Za-z0-9_-]+", scenario_directory) is None:
        raise ValueError("Config field 'scenario_directory' must be a single directory name.")
    config.setdefault("collection_name", dataset)
    config.setdefault("document_prefix", "passage: ")
    config.setdefault("query_prefix", "query: ")
    for key in ("scenario_name", "collection_name", "document_prefix", "query_prefix"):
        if not isinstance(config[key], str):
            raise ValueError(f"Config field '{key}' must be a string.")

    if "db_url" not in config:
        if backend == "bm25":
            config["db_url"] = ":memory:"
        elif backend == "qdrant" and "qdrant_url" in config:
            config["db_url"] = config["qdrant_url"]
        else:
            config["db_url"] = default_database_url(backend)
    connection = config["db_url"]
    if not isinstance(connection, str) or not connection.strip():
        raise ValueError("Config field 'db_url' must be a non-empty string.")
    if backend == "bm25" and connection != ":memory:":
        config["db_url"] = str((config_dir / Path(connection).expanduser()).resolve())

    k_values = config.setdefault("k_values", [1, 3, 5])
    if not isinstance(k_values, list) or not k_values:
        raise ValueError("Config field 'k_values' must be a non-empty list.")
    if any(type(value) is not int or value < 1 for value in k_values):
        raise ValueError("Every value in 'k_values' must be a positive integer.")
    if len(set(k_values)) != len(k_values):
        raise ValueError("Config field 'k_values' must not contain duplicates.")
    batch_size = config.setdefault("batch_size", 64)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Config field 'batch_size' must be a positive integer.")
    return config


def validate_dataset(dataset: RetrievalDataset) -> None:
    """Check IDs and ensure that every scored query can see its references."""
    if not dataset.documents or not dataset.queries:
        raise ValueError("A benchmark dataset must contain documents and queries.")
    document_ids: set[str] = set()
    result_ids: set[str] = set()
    scoped_results: set[tuple[str, str]] = set()
    for document in dataset.documents:
        if document.id in document_ids:
            raise ValueError(f"Duplicate document ID: {document.id!r}.")
        document_ids.add(document.id)
        result_id = document.id
        if dataset.result_group_field is not None:
            value = document.metadata.get(dataset.result_group_field)
            if value is None:
                raise ValueError(f"Document {document.id!r} has no {dataset.result_group_field!r}.")
            result_id = str(value)
        result_ids.add(result_id)
        if document.scope_id is not None:
            scoped_results.add((document.scope_id, result_id))

    query_ids: set[str] = set()
    for query in dataset.queries:
        if query.id in query_ids:
            raise ValueError(f"Duplicate query ID: {query.id!r}.")
        if not query.text.strip() or query.id not in dataset.relevance:
            raise ValueError(f"Query {query.id!r} needs text and an entry in the relevance table.")
        query_ids.add(query.id)
        for expected in dataset.relevance[query.id]:
            if expected not in result_ids or (
                query.scope_id is not None and (query.scope_id, expected) not in scoped_results
            ):
                raise ValueError(f"Query {query.id!r} cannot retrieve its reference {expected!r}.")


def create_run_directory(results_root: Path) -> tuple[Path, str]:
    results_root.mkdir(parents=True, exist_ok=True)
    existing_numbers = []
    for child in results_root.iterdir():
        if child.is_dir() and (match := re.match(r"^(\d+)_", child.name)):
            existing_numbers.append(int(match.group(1)))
    run_number = max(existing_numbers, default=0) + 1
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    while True:
        run_id = f"{run_number:04d}_{timestamp}"
        run_directory = results_root / run_id
        try:
            run_directory.mkdir()
            return run_directory, run_id
        except FileExistsError:
            run_number += 1


def _point_id(document_id: str, scenario_name: str) -> str:
    try:
        canonical_id = str(uuid.UUID(document_id))
    except ValueError:
        canonical_id = None
    if canonical_id == document_id:
        return document_id
    return str(uuid.uuid5(UUID_NAMESPACE, f"{scenario_name}:{document_id}"))


def _index_documents(
    database: DatabaseAdapter,
    dataset: RetrievalDataset,
    model: SentenceTransformer | None,
    config: dict[str, Any],
) -> None:
    documents = dataset.documents
    batch_size = config["batch_size"]
    prefix = config["document_prefix"]
    for start in range(0, len(documents), batch_size):
        batch = documents[start:start + batch_size]
        vectors = None
        if model is not None:
            vectors = model.encode(
                [prefix + document.text for document in batch],
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        database.upsert([
            DatabaseRecord(
                id=_point_id(document.id, config["scenario_name"]),
                payload={
                    **document.metadata,
                    "text": document.text,
                    "doc_id": document.id,
                    "scope_id": document.scope_id,
                },
                vector=vectors[index].tolist() if vectors is not None else None,
            )
            for index, document in enumerate(batch)
        ])
        indexed = start + len(batch)
        if model is not None or indexed == len(documents):
            print(f"Indexed {indexed}/{len(documents)}", flush=True)


def _evaluate_queries(
    database: DatabaseAdapter,
    dataset: RetrievalDataset,
    model: SentenceTransformer | None,
    config: dict[str, Any],
    queries: list[Query],
) -> list[dict[str, Any]]:
    k_values = sorted(config["k_values"])
    limit = max(k_values)
    group_field = dataset.result_group_field
    vectors = None
    if model is not None:
        vectors = model.encode(
            [config["query_prefix"] + query.text for query in queries],
            batch_size=config["batch_size"],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    rows = []
    for index, query in enumerate(queries):
        hits = database.search(
            query=query.text,
            vector=vectors[index].tolist() if vectors is not None else None,
            limit=limit * dataset.candidate_multiplier,
            scope_id=query.scope_id,
        )
        if group_field is not None:
            hits = group_search_hits(hits, group_field, limit)
        retrieved = [str(hit.payload[group_field or "doc_id"]) for hit in hits]
        expected = dataset.relevance[query.id]
        relevant = set(expected)
        scores = retrieval_metrics(retrieved, [list(expected)] if expected else [], k_values)
        del scores["evidence_complete"]
        rows.append({
            "query_id": query.id,
            "group": query.group,
            **query.report_fields,
            "query": query.text,
            "expected_doc_ids": "|".join(expected),
            "retrieved_doc_ids": "|".join(retrieved),
            "first_relevant_rank": next(
                (rank for rank, identifier in enumerate(retrieved, 1) if identifier in relevant),
                None,
            ),
            **scores,
        })
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_reports(
    run_directory: Path,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    backend = config["backend"]
    scenario_directory = run_directory / config["scenario_directory"]
    subject_directory = scenario_directory / backend
    metric_keys = [
        "mrr",
        *(f"{metric}_at_{k}" for k in sorted(config["k_values"]) for metric in ("recall", "precision")),
    ]
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)

    include_scored_count = any(row["mrr"] is None for row in rows)
    summaries = []
    for group, group_rows in [*groups.items(), ("ALL", rows)]:
        scored = [row for row in group_rows if row["mrr"] is not None]
        summary = {"group": group, "backend": backend, "queries_total": len(group_rows)}
        for key in metric_keys:
            summary[key] = sum(row[key] for row in scored) / len(scored) if scored else None
        if include_scored_count:
            summary["queries_scored"] = len(scored)
        summaries.append(summary)

    _write_csv(subject_directory / "per_query.csv", rows)
    _write_csv(subject_directory / "summary.csv", summaries)
    _write_csv(scenario_directory / "summary.csv", summaries)
    _write_csv(run_directory / "summary.csv", [{"scenario": config["scenario_name"], **summaries[-1]}])
    return summaries[-1]


def run_benchmark(config: dict[str, Any], query_limit: int | None = None) -> Path:
    if query_limit is not None and query_limit < 1:
        raise ValueError("Query limit must be at least 1.")
    dataset = DATASET_LOADERS[config["dataset"]](config)
    validate_dataset(dataset)
    queries = dataset.queries[:query_limit]

    collection_base = re.sub(r"[^A-Za-z0-9_-]+", "_", config["collection_name"]).strip("_")
    collection_name = f"{collection_base}_{uuid.uuid4().hex}"
    database = create_database_adapter(config["backend"], config["db_url"], collection_name)
    initialized = False
    try:
        if database.dataset_exists():
            raise ValueError(f"Benchmark index {collection_name!r} already exists.")
        model = None
        vector_size = None
        if database.requires_embeddings:
            model_name = config.get("embedding_model")
            if not isinstance(model_name, str) or not model_name.strip():
                raise ValueError("This backend requires 'embedding_model' in the benchmark config.")
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
            vector_size = model.get_sentence_embedding_dimension()
            if not isinstance(vector_size, int) or vector_size < 1:
                raise ValueError(f"Could not determine embedding size for {model_name}.")

        database.initialize(vector_size)
        initialized = True
        run_directory, run_id = create_run_directory(config["results_dir"])
        snapshot = {
            **config,
            "run_id": run_id,
            "collection_name": collection_name,
            "scenario": config["scenario_name"],
            "query_limit": query_limit,
        }
        has_scoped_queries = any(query.scope_id is not None for query in queries)
        metadata = {
            "scenario": config["scenario_name"],
            "backend": config["backend"],
            "documents_total": len(dataset.documents),
            "queries_total": len(queries),
            "search_scope": "per_query" if has_scoped_queries else "full_corpus",
            "result_group_field": dataset.result_group_field,
        }
        for name, content in (("config.json", snapshot), ("metadata.json", metadata)):
            with (run_directory / name).open("w", encoding="utf-8") as file:
                json.dump(content, file, ensure_ascii=False, indent=2, default=str)

        _index_documents(database, dataset, model, config)
        rows = _evaluate_queries(database, dataset, model, config, queries)
        overall = _write_reports(run_directory, rows, config)
    finally:
        try:
            if initialized:
                database.delete_dataset()
        finally:
            database.close()

    print(f"\n=== {config['scenario_name']}, {config['backend']} ===")
    print(f"Queries: {overall['queries_total']}")
    for metric, value in overall.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
    print(f"\nResults: {run_directory}")
    return run_directory


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a retrieval benchmark from a JSON config.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"JSON configuration file (default: {DEFAULT_CONFIG}).",
    )
    parser.add_argument(
        "--limit-queries",
        type=int,
        help="Evaluate only the first N queries (the full corpus is still indexed).",
    )
    args = parser.parse_args()
    try:
        run_benchmark(load_config(args.config), args.limit_queries)
    except (ValueError, FileNotFoundError, DatabaseConnectionError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
