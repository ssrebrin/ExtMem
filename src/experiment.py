from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from database import BM25Adapter, DatabaseRecord
from project_paths import EXAMPLES_DIR, RESULTS_DIR as PROJECT_RESULTS_DIR


DATA_DIR = EXAMPLES_DIR
FACTS_PATH = DATA_DIR / "facts.json"
QUERIES_PATH = DATA_DIR / "queries.json"
RESULTS_DIR = PROJECT_RESULTS_DIR / "examples" / "llm"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_CHAT_MODEL = "llama3.1:8b"
DEFAULT_EMBED_MODEL = "nomic-embed-text:latest"
DEFAULT_TOP_K = 3


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_data(facts: Any, queries: Any) -> None:
    if not isinstance(facts, list) or not facts:
        raise ValueError(f"Expected a non-empty facts list in {FACTS_PATH}.")
    if not isinstance(queries, list) or not queries:
        raise ValueError(f"Expected a non-empty queries list in {QUERIES_PATH}.")

    fact_ids = set()
    for fact in facts:
        if not isinstance(fact, dict) or not all(
            isinstance(fact.get(key), str) and fact[key].strip()
            for key in ("id", "text")
        ):
            raise ValueError("Each fact must contain non-empty string id and text fields.")
        if fact["id"] in fact_ids:
            raise ValueError(f"Duplicate fact id: {fact['id']}")
        fact_ids.add(fact["id"])

    query_ids = set()
    for query in queries:
        if not isinstance(query, dict) or not all(
            isinstance(query.get(key), str) and query[key].strip()
            for key in ("id", "query", "type", "expected_answer")
        ):
            raise ValueError(
                "Each query must contain non-empty id, query, type, and expected_answer fields."
            )
        if query["id"] in query_ids:
            raise ValueError(f"Duplicate query id: {query['id']}")
        query_ids.add(query["id"])
        expected_ids = query.get("expected_ids")
        if not isinstance(expected_ids, list) or any(
            not isinstance(fact_id, str) or fact_id not in fact_ids
            for fact_id in expected_ids
        ):
            raise ValueError(f"Invalid expected_ids for query {query['id']}.")


def ollama_request(
    base_url: str,
    endpoint: str,
    payload: dict[str, Any],
    timeout: int,
) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}{endpoint}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama returned HTTP {error.code} for {endpoint}: {detail}"
        ) from error
    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Cannot connect to Ollama at {base_url}: {error.reason}"
        ) from error

    if not isinstance(result, dict):
        raise ValueError(f"Ollama returned an invalid response for {endpoint}.")
    return result


class BM25Retriever:
    def __init__(self, facts: list[dict[str, str]]) -> None:
        self.database = BM25Adapter(":memory:", "memory_research_facts")
        self.database.initialize()
        self.database.upsert([
            DatabaseRecord(
                id=fact["id"],
                payload={"fact_id": fact["id"], "text": fact["text"]},
            )
            for fact in facts
        ])

    def search(self, query: str, limit: int) -> list[dict[str, str]]:
        hits = self.database.search(query, None, limit)
        return [
            {"id": str(hit.payload["fact_id"]), "text": str(hit.payload["text"])}
            for hit in hits
        ]

    def close(self) -> None:
        self.database.close()


class VectorRetriever:
    def __init__(
        self,
        facts: list[dict[str, str]],
        base_url: str,
        model: str,
        timeout: int,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        embeddings_response = ollama_request(
            base_url,
            "/api/embed",
            {
                "model": model,
                "input": [f"search_document: {fact['text']}" for fact in facts],
            },
            timeout,
        )
        embeddings = embeddings_response.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(facts):
            raise ValueError("Ollama returned an unexpected number of fact embeddings.")
        self.facts = facts
        self.embeddings = [
            self._validate_embedding(embedding, "fact")
            for embedding in embeddings
        ]

    @staticmethod
    def _validate_embedding(value: Any, label: str) -> list[float]:
        if not isinstance(value, list) or not value:
            raise ValueError(f"Ollama returned an invalid {label} embedding.")
        try:
            embedding = [float(component) for component in value]
        except (TypeError, ValueError) as error:
            raise ValueError(f"Ollama returned a non-numeric {label} embedding.") from error
        if not all(math.isfinite(component) for component in embedding):
            raise ValueError(f"Ollama returned a non-finite {label} embedding.")
        return embedding

    def search(self, query: str, limit: int) -> list[dict[str, str]]:
        response = ollama_request(
            self.base_url,
            "/api/embed",
            {"model": self.model, "input": f"search_query: {query}"},
            self.timeout,
        )
        embeddings = response.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != 1:
            raise ValueError("Ollama returned an unexpected query embedding response.")
        query_embedding = self._validate_embedding(embeddings[0], "query")

        scored_facts = []
        for fact, embedding in zip(self.facts, self.embeddings):
            if len(query_embedding) != len(embedding):
                raise ValueError("Fact and query embedding dimensions do not match.")
            dot_product = sum(a * b for a, b in zip(query_embedding, embedding))
            query_norm = math.sqrt(sum(component * component for component in query_embedding))
            fact_norm = math.sqrt(sum(component * component for component in embedding))
            similarity = dot_product / (query_norm * fact_norm) if query_norm and fact_norm else 0
            scored_facts.append((similarity, fact))

        scored_facts.sort(key=lambda item: (-item[0], item[1]["id"]))
        return [
            {"id": fact["id"], "text": fact["text"]}
            for _, fact in scored_facts[:limit]
        ]


def build_prompt(
    query: str,
    context: list[dict[str, str]],
) -> list[dict[str, str]]:
    context_json = json.dumps(context, ensure_ascii=False)
    return [
        {
            "role": "system",
            "content": (
                "Ты отвечаешь на вопрос только по переданному контексту. "
                "Не используй знания из памяти модели. Если контекст не содержит "
                "ответа, верни ровно «Недостаточно данных.» и пустой список evidence_ids. "
                "Иначе дай краткий ответ на русском языке и укажи id только тех фактов "
                "из контекста, которые прямо подтверждают ответ. "
                "Ответь одним JSON-объектом вида "
                '{"answer":"...","evidence_ids":["f1"]}.'
            ),
        },
        {
            "role": "user",
            "content": f"Вопрос: {query}\nКонтекст (факты с id): {context_json}",
        },
    ]


def parse_model_response(content: Any) -> tuple[str, list[str]]:
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Ollama returned an empty chat response.")
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Ollama response is not valid JSON: {content}") from error
    if not isinstance(parsed, dict) or not isinstance(parsed.get("answer"), str):
        raise ValueError("Ollama response JSON must contain a string 'answer'.")
    evidence_ids = parsed.get("evidence_ids")
    if not isinstance(evidence_ids, list) or any(
        not isinstance(fact_id, str) for fact_id in evidence_ids
    ):
        raise ValueError("Ollama response JSON must contain a string-list 'evidence_ids'.")
    return parsed["answer"].strip(), evidence_ids


def normalized_answer(answer: str) -> str:
    answer = answer.casefold().replace("ё", "е")
    answer = re.sub(r"[^\w\s]", " ", answer, flags=re.UNICODE)
    return " ".join(answer.split())


def score_case(
    query: dict[str, Any],
    config: str,
    method: str,
    context: list[dict[str, str]],
    retrieval_ms: float,
    model: str,
    base_url: str,
    timeout: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    response = ollama_request(
        base_url,
        "/api/chat",
        {
            "model": model,
            "messages": build_prompt(query["query"], context),
            "format": "json",
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout,
    )
    generation_ms = (time.perf_counter() - started) * 1000
    message = response.get("message")
    if not isinstance(message, dict):
        raise ValueError("Ollama chat response does not contain a message.")
    answer, cited_ids = parse_model_response(message.get("content"))

    expected_ids = set(query["expected_ids"])
    context_ids = {fact["id"] for fact in context}
    valid_citations = set(cited_ids) & context_ids
    true_positives = len(valid_citations & expected_ids)
    fact_precision = true_positives / len(valid_citations) if valid_citations else 0.0
    fact_recall = true_positives / len(expected_ids) if expected_ids else None
    fact_f1 = (
        2 * fact_precision * fact_recall / (fact_precision + fact_recall)
        if fact_recall is not None and fact_precision + fact_recall
        else (0.0 if fact_recall is not None else None)
    )
    evidence_recall = (
        len(context_ids & expected_ids) / len(expected_ids)
        if expected_ids
        else None
    )
    exact_match = normalized_answer(answer) == normalized_answer(query["expected_answer"])
    prompt_tokens = response.get("prompt_eval_count", 0)
    completion_tokens = response.get("eval_count", 0)
    if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
        raise ValueError("Ollama did not return valid token usage counts.")

    return {
        "query_id": query["id"],
        "query": query["query"],
        "type": query["type"],
        "config": config,
        "method": method,
        "answer": answer,
        "expected_answer": query["expected_answer"],
        "answer_correct": exact_match,
        "exact_match": exact_match,
        "expected_fact_ids": "|".join(sorted(expected_ids)),
        "context_fact_ids": "|".join(fact["id"] for fact in context),
        "cited_fact_ids": "|".join(sorted(valid_citations)),
        "fact_precision": fact_precision if expected_ids else None,
        "fact_recall": fact_recall,
        "fact_f1": fact_f1,
        "evidence_recall": evidence_recall,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "retrieval_latency_ms": round(retrieval_ms, 2),
        "generation_latency_ms": round(generation_ms, 2),
        "total_latency_ms": round(retrieval_ms + generation_ms, 2),
    }


def summarize(rows: list[dict[str, Any]], metadata: dict[str, Any]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["config"], row["method"])].append(row)

    results = {}
    for (config, method), group in sorted(groups.items()):
        key = config if method == "shared" else f"{config}:{method}"

        def average(field: str) -> float | None:
            values = [row[field] for row in group if row[field] is not None]
            if not values:
                return None
            return sum(values) / len(values)

        positive = [row for row in group if row["fact_f1"] is not None]
        results[key] = {
            "runs": len(group),
            "accuracy": average("answer_correct"),
            "exact_match": average("exact_match"),
            "fact_precision": (
                sum(row["fact_precision"] for row in positive) / len(positive)
                if positive else None
            ),
            "fact_recall": (
                sum(row["fact_recall"] for row in positive) / len(positive)
                if positive else None
            ),
            "fact_f1": (
                sum(row["fact_f1"] for row in positive) / len(positive)
                if positive else None
            ),
            "evidence_recall": (
                sum(row["evidence_recall"] for row in positive) / len(positive)
                if positive else None
            ),
            "avg_prompt_tokens": average("prompt_tokens"),
            "avg_completion_tokens": average("completion_tokens"),
            "avg_total_tokens": average("total_tokens"),
            "avg_retrieval_latency_ms": average("retrieval_latency_ms"),
            "avg_generation_latency_ms": average("generation_latency_ms"),
            "avg_total_latency_ms": average("total_latency_ms"),
        }
    return {**metadata, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run C0/C1/C2 memory experiments with a local Ollama model."
    )
    parser.add_argument("--queries", type=Path, default=QUERIES_PATH)
    parser.add_argument("--facts", type=Path, default=FACTS_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--model", default=DEFAULT_CHAT_MODEL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("bm25", "vector"),
        default=["bm25", "vector"],
        help="C1 retrieval methods to compare.",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument(
        "--limit-queries",
        type=int,
        help="Run only the first N queries (useful for a quick smoke test).",
    )
    args = parser.parse_args()
    if args.top_k < 1 or args.timeout < 1:
        parser.error("--top-k and --timeout must be positive.")
    if args.limit_queries is not None and args.limit_queries < 1:
        parser.error("--limit-queries must be positive.")

    facts = load_json(args.facts)
    queries = load_json(args.queries)
    validate_data(facts, queries)
    if args.limit_queries is not None:
        queries = queries[:args.limit_queries]
    facts_by_id = {fact["id"]: fact for fact in facts}
    methods: dict[str, Any] = {}
    bm25_retriever = None
    if "bm25" in args.methods:
        bm25_retriever = BM25Retriever(facts)
        methods["bm25"] = bm25_retriever
    if "vector" in args.methods:
        methods["vector"] = VectorRetriever(
            facts,
            args.ollama_url,
            args.embedding_model,
            args.timeout,
        )

    rows = []
    try:
        for query in queries:
            print(f"Обработка {query['id']}: {query['query']}")
            rows.append(score_case(
                query,
                "C0",
                "shared",
                [],
                0.0,
                args.model,
                args.ollama_url,
                args.timeout,
            ))
            for method_name, retriever in methods.items():
                retrieval_started = time.perf_counter()
                context = retriever.search(query["query"], args.top_k)
                retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
                rows.append(score_case(
                    query,
                    "C1",
                    method_name,
                    context,
                    retrieval_ms,
                    args.model,
                    args.ollama_url,
                    args.timeout,
                ))
            oracle_context = [
                {"id": fact_id, "text": facts_by_id[fact_id]["text"]}
                for fact_id in query["expected_ids"]
            ]
            rows.append(score_case(
                query,
                "C2",
                "shared",
                oracle_context,
                0.0,
                args.model,
                args.ollama_url,
                args.timeout,
            ))
    finally:
        if bm25_retriever is not None:
            bm25_retriever.close()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    per_query_path = args.results_dir / "per_query.csv"
    with per_query_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "queries_total": len(queries),
        "runs_total": len(rows),
        "methods": args.methods,
        "shared_controls": ["C0", "C2"],
        "model": args.model,
        "embedding_model": args.embedding_model if "vector" in methods else None,
        "top_k": args.top_k,
    }
    summary = summarize(rows, metadata)
    summary_path = args.results_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print("\nСводка по конфигурациям:")
    for name, metrics in summary["results"].items():
        print(
            f"{name}: accuracy={metrics['accuracy']:.3f}, "
            f"fact_f1={metrics['fact_f1']}, "
            f"evidence_recall={metrics['evidence_recall']}, "
            f"tokens={metrics['avg_total_tokens']:.1f}, "
            f"latency_ms={metrics['avg_total_latency_ms']:.1f}"
        )
    print(f"\nПодробные результаты: {per_query_path}")
    print(f"Сводка: {summary_path}")


if __name__ == "__main__":
    main()
