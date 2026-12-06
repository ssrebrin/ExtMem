"""Execute one configured experiment on the canonical memory dataset."""
from __future__ import annotations

import hashlib
import inspect
import json
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

from experiment import build_prompt, parse_model_response
from project_paths import SOURCE_DIR, display_path

from .context import pack_context
from .data import digest, dump, snapshot, validate
from .inventory import inventory
from .llm import LLMAdapter, create_llm, model_settings
from .memory import Evidence, MemoryAdapter, create_memory, resolve_hits
from .metrics import answer_metrics, context_evidence_recall, retrieval_metrics
from .resources import sample


def load_experiment(path: Path) -> tuple[dict, dict]:
    saved = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(saved, dict):
        raise ValueError("The experiment config must be a JSON object.")
    replay = "experiment" in saved
    config = saved["experiment"] if replay else saved
    if not isinstance(config, dict):
        raise ValueError("The experiment config must be a JSON object.")
    paths = ("dataset_path", "output_dir") if replay else ("protocol", "dataset_path", "output_dir")
    for key in paths:
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f"Expected a path in {key!r}.")
        config[key] = str((path.resolve().parent / Path(config[key]).expanduser()).resolve())
    methods = config.get("methods")
    if not isinstance(methods, dict) or not methods:
        raise ValueError("'methods' must be a non-empty mapping of names to adapter settings.")
    for settings in methods.values():
        if not isinstance(settings, dict) or not isinstance(settings.get("adapter"), str):
            raise ValueError("Each method must have an adapter name.")
        if settings.get("adapter") == "bm25" and settings.get("db_url") not in (None, ":memory:"):
            if not isinstance(settings["db_url"], str):
                raise ValueError("BM25 db_url must be a SQLite path or ':memory:'.")
            settings["db_url"] = str((path.resolve().parent / Path(settings["db_url"]).expanduser()).resolve())
        if "storage_root" in settings:
            if settings["adapter"] != "qdrant" or not isinstance(settings["storage_root"], str) or not settings["storage_root"]:
                raise ValueError("storage_root must name the Qdrant collections directory.")
            settings["storage_root"] = str((path.resolve().parent / Path(settings["storage_root"]).expanduser()).resolve())
        if "service_pid" in settings and (type(settings["service_pid"]) is not int or settings["service_pid"] < 1):
            raise ValueError("service_pid must be a positive PID.")
    if "llm_pid" in config and (type(config["llm_pid"]) is not int or config["llm_pid"] < 1):
        raise ValueError("llm_pid must be a positive PID.")
    protocol = saved.get("protocol") if replay else json.loads(Path(config["protocol"]).read_text(encoding="utf-8"))
    if not isinstance(protocol, dict) or "protocol_version" not in protocol:
        raise ValueError("The protocol config must declare 'protocol_version'.")
    return config, protocol


def select_queries(dataset: dict, selection: str) -> list[dict]:
    if selection == "all":
        return dataset["queries"]
    if selection != "diagnostic":
        raise ValueError("query_selection must be 'diagnostic' or 'all'.")
    group = f"{dataset['metadata']['split']}_g0000"
    suffixes = (
        "s0_direct", "s0_multi_hop", "s0_negative", "s1_current_cache",
        "s2_current_database", "s3_current_region", "s4_current_database", "s5_current_cache",
    )
    by_id = {query["id"]: query for query in dataset["queries"]}
    return [by_id[f"{group}_{suffix}"] for suffix in suffixes]


class RunLog:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.rows: list[dict] = []
        self.error_count = 0
        for filename in ("operations.jsonl", "errors.jsonl", "per_query.jsonl", "resources.jsonl"):
            (directory / filename).touch()

    def append(self, filename: str, entry: dict) -> None:
        with (self.directory / filename).open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")

    def error(self, stage: str, error: BaseException, **fields: object) -> dict:
        details = {"error_stage": stage, "error_type": type(error).__name__, "error": str(error)}
        self.append("errors.jsonl", {**fields, **details})
        self.error_count += 1
        return details

    def query(self, row: dict) -> None:
        self.append("per_query.jsonl", row)
        self.rows.append(row)

    def operation(self, stage: str, action: Callable[[], None], **fields: object) -> dict | None:
        started = perf_counter()
        failure = None
        try:
            action()
        except Exception as error:
            failure = self.error(stage, error, **fields)
        self.append("operations.jsonl", {
            **fields, "operation": stage, "status": "error" if failure else "ok",
            "latency_ms": (perf_counter() - started) * 1000, **(failure or {}),
        })
        return failure


def _retrieve(
    memory: MemoryAdapter | None,
    unavailable: dict | None,
    query: dict,
    case: dict,
    active: dict[str, Evidence],
    history: dict[str, Evidence],
    settings: dict,
    log: RunLog,
) -> tuple[dict, list[dict]]:
    started = perf_counter()
    failure = unavailable
    ids: list[str] = []
    context: list[dict] = []
    diagnostics = {}
    if failure is None and memory is not None:
        try:
            limit = settings["candidate_limit"]
            resolved = resolve_hits(memory.search(query["text"], limit), active, history, limit)
            ids = resolved.ids
            context = resolved.context
            count = len(ids) or 1
            diagnostics = {
                "stale_versions": resolved.stale_versions,
                "deleted_facts": resolved.deleted_facts,
                "stale_rate": (len(resolved.stale_versions) + len(resolved.deleted_facts)) / count,
                "stale_version_rate": len(resolved.stale_versions) / count,
                "deleted_fact_rate": len(resolved.deleted_facts) / count,
                "adjacent_score_ties": resolved.tied_hits,
            }
            if hasattr(memory, "search_status"):
                diagnostics["search_status"] = memory.search_status
        except Exception as error:
            failure = log.error("retrieval", error, **case)
    if unavailable is not None:
        failure = log.error("retrieval", RuntimeError(unavailable["error"]), **case,
                            upstream_stage=unavailable["error_stage"])
    row = {
        **case, "status": "error" if failure else "ok", **(failure or {}),
        "retrieved_ids": ids, "expected_evidence_sets": query["evidence_sets"],
        "retrieval_latency_ms": (perf_counter() - started) * 1000 if unavailable is None else None,
        **diagnostics, **retrieval_metrics(ids, query["evidence_sets"], settings["k_values"]),
    }
    return row, context


def _generate(
    llm: LLMAdapter,
    query: dict,
    case: dict,
    candidates: list[dict],
    retrieval: dict | None,
    budget: int,
    log: RunLog,
) -> dict:
    row = {
        **case, "budget": budget, "expected_answers": query["answers"],
        "candidate_ids": [item["id"] for item in candidates],
        "answerable": bool(query["evidence_sets"]),
    }
    stage = "context"
    try:
        if retrieval is not None and retrieval["status"] != "ok":
            stage = "upstream_retrieval"
            raise RuntimeError("Generation was skipped because retrieval failed.")
        context, packing = pack_context(query["text"], candidates, budget, llm.count_tokens)
        messages = build_prompt(query["text"], context)
        context_ids = [item["id"] for item in context]
        row.update(packing, context_ids=context_ids, messages_sha256=digest(messages))
        row["evidence_recall"] = context_evidence_recall(context_ids, query["evidence_sets"])
        if case["method"] == "oracle":
            row["oracle_evidence_complete"] = len(context) == len(candidates)
        stage = "generation"
        started = perf_counter()
        result = llm.generate(messages)
        generation_ms = (perf_counter() - started) * 1000
        retrieval_ms = retrieval["retrieval_latency_ms"] if retrieval is not None else 0.0
        row.update(
            raw_response=result.content, prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
            finish_reason=result.finish_reason, generation_latency_ms=generation_ms, retrieval_latency_ms=retrieval_ms,
            runtime_load_ms=result.runtime_load_ms,
            total_latency_ms=retrieval_ms + packing["context_preparation_ms"] + generation_ms,
        )
        if result.prompt_tokens != packing["input_tokens_probe"] or result.prompt_tokens > budget:
            raise ValueError("Generation input token count differs from the probe or exceeds the budget.")
        if result.finish_reason == "length":
            raise ValueError("Generation hit the output token limit.")
        stage = "response_parsing"
        answer, citations = parse_model_response(result.content)
        scores = answer_metrics(answer, citations, context_ids, query)
        return {
            **row, "status": "ok", "answer": answer, "cited_ids": citations,
            **scores, "abstention_correct": scores["answer_correct"] if not row["answerable"] else None,
        }
    except Exception as error:
        return {
            **row, "status": "error", **log.error(stage, error, **case),
            "answer_correct": False, "supported_answer_correct": False,
            "abstention_correct": False if not row["answerable"] else None,
        }


def percentile(samples: list[float], fraction: float) -> float | None:
    if not samples:
        return None
    values = sorted(samples)
    position = (len(values) - 1) * fraction
    index = int(position)
    return values[index] + (values[min(index + 1, len(values) - 1)] - values[index]) * (position - index)


def _summary(rows: list[dict]) -> dict:
    by_method: dict[str, list[dict]] = {}
    for row in rows:
        by_method.setdefault(f"{row['phase']}:{row['method']}", []).append(row)
    results = {}
    for key, group in by_method.items():
        fields = {
            "retrieval": ("mrr", "stale_rate", "stale_version_rate", "deleted_fact_rate", "evidence_complete"),
            "generation": ("answer_correct", "supported_answer_correct", "abstention_correct",
                           "evidence_recall", "citation_precision", "citation_recall", "citation_f1",
                           "invalid_citation_count", "prompt_tokens", "completion_tokens"),
        }[key.split(":")[0]]
        scores = set(fields)
        scores.update(
            name for row in group for name in row if name.startswith(("recall_at_", "precision_at_"))
        )
        values = {}
        for field in sorted(scores):
            samples = [row[field] for row in group if row.get(field) is not None]
            values[field] = mean(samples) if samples else None
        for field in ("retrieval_latency_ms", "context_preparation_ms", "generation_latency_ms", "total_latency_ms"):
            if not any(field in row for row in group):
                continue
            samples = [row[field] for row in group if row["status"] == "ok" and row.get(field) is not None]
            values[f"{field}_p50"] = percentile(samples, 0.50)
            values[f"{field}_p95"] = percentile(samples, 0.95)
        results[key] = {"rows": len(group), "errors": sum(row["status"] != "ok" for row in group), **values}
    return results


def verify_state(memory: MemoryAdapter, active: dict[str, Evidence]) -> None:
    expected = sorted((item.id, item.text) for item in active.values())
    if sorted(memory.records()) != expected:
        raise ValueError("The adapter's stored IDs or texts differ from the canonical state.")


@dataclass(frozen=True)
class RunOutcome:
    path: Path
    errors: int


def execute(config: dict, protocol: dict) -> RunOutcome:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}_{uuid.uuid4().hex[:8]}"
    output_root = Path(config["output_dir"])
    output = output_root / run_id
    output.mkdir(parents=True, exist_ok=False)
    log = RunLog(output)
    saved_config = {"experiment": config, "protocol": protocol}
    dump(output / "config.json", saved_config)
    source_paths = sorted(Path(__file__).parent.glob("*.py")) + [SOURCE_DIR / "database.py", SOURCE_DIR / "experiment.py"]
    vector_settings = config["methods"].get("vector", {})
    manifest = {
        "run_id": run_id, "status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": config["dataset_path"], "config_sha256": digest(saved_config),
        "protocol": protocol["protocol_version"], "pilot_only": config.get("pilot_only", False),
        "embedding": vector_settings.get("embedding", "e5") if vector_settings else None,
        "vector_engine": vector_settings.get("adapter"),
        "prompt_template": build_prompt("<QUESTION>", [{"id": "<ID>", "text": "<TEXT>"}]),
        "prompt_builder_sha256": hashlib.sha256(inspect.getsource(build_prompt).encode()).hexdigest(),
        "source_sha256": {display_path(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
        "warmup": "one query per state and available method",
        "token_probe_warms_generation": config.get("llm_model") is not None,
    }
    dump(output / "manifest.json", manifest)
    memories: dict[str, MemoryAdapter] = {}
    unavailable: dict[str, dict] = {}
    descriptions: dict[str, dict] = {}
    selected: list[dict] = []
    identity = None
    fatal = False
    stage = "setup"
    try:
        dump(output / "environment.json", inventory())
        dataset = json.loads(Path(config["dataset_path"]).read_text(encoding="utf-8"))
        validation = validate(dataset)
        manifest["dataset_sha256"] = digest(dataset)
        dump(output / "dataset_validation.json", validation)
        selected = select_queries(dataset, config.get("query_selection", "diagnostic"))
        if not selected:
            raise ValueError("The selected scenario needs at least one query.")
        budget = config.get("context_budget", protocol["context"]["pilot_budget"])
        retrieval = protocol["retrieval"]
        methods = config["methods"]
        if not methods or any(re.fullmatch(r"[a-z0-9_-]+", method) is None for method in methods):
            raise ValueError("Choose at least one memory method, named with lowercase letters, digits, _ or -.")
        if methods.keys() & {"no_memory", "oracle"}:
            raise ValueError("no_memory and oracle are reserved names for evaluation controls.")
        if type(budget) is not int or budget < 1:
            raise ValueError("The input token budget must be a positive integer.")
        k_values = retrieval["k_values"]
        candidates = retrieval["candidate_limit"]
        if (
            not isinstance(k_values, list) or not k_values
            or any(type(k) is not int or k < 1 for k in k_values)
            or len(set(k_values)) != len(k_values)
            or type(candidates) is not int or candidates < max(k_values)
        ):
            raise ValueError("Expected unique positive k_values and a candidate_limit at least as large as max(k_values).")

        settings = model_settings(protocol, config)
        llm = None
        if settings is not None:
            stage = "identify_model"
            if budget + settings["num_predict"] > settings["num_ctx"]:
                raise ValueError("The input budget and output reserve exceed the model context window.")
            llm = create_llm(settings)
            started = perf_counter()
            identity = {"profile": config["llm_model"], "settings": settings, "resolved": llm.identify()}
            log.append("operations.jsonl", {
                "operation": "identify_model", "status": "ok", "latency_ms": (perf_counter() - started) * 1000,
            })
            dump(output / "model_config.json", identity)
            manifest["model_config_sha256"] = digest(identity)
        dump(output / "manifest.json", manifest)

        stage = "run"
        for method, spec in methods.items():
            index_name = f"{'stage3_pilot' if config.get('pilot_only') else 'memory_experiment'}_{run_id}_{method}"
            failure = log.operation(
                "create_adapter", lambda: memories.update({method: create_memory(spec, protocol, index_name)}),
                method=method,
            )
            if failure:
                unavailable[method] = failure

        history: dict[str, Evidence] = {}
        for step in range(len(dataset["events"]) + 1):
            active = {
                fact_id: Evidence.from_fact(fact)
                for fact_id, fact in snapshot(dataset, step).items()
            }
            history.update((item.id, item) for item in active.values())
            operations = dataset["events"][step - 1]["operations"] if step else []
            for method, memory in memories.items():
                if method in unavailable:
                    continue
                changes_log = []
                if step == 0:
                    action = lambda: memory.initialize(dataset["facts"], dataset["entities"])
                else:
                    def action() -> None:
                        for operation in operations:
                            started = perf_counter()
                            status = "ok"
                            try:
                                memory.apply_changes([operation])
                            except Exception:
                                status = "error"
                                raise
                            finally:
                                changes_log.append({
                                    "method": method, "step": step, "operation": operation["operation"],
                                    "fact_id": operation["fact_id"], "status": status,
                                    "latency_ms": (perf_counter() - started) * 1000,
                                })
                failure = log.operation(
                    "apply_event" if step else "initialize", action, method=method, step=step,
                    active_facts=len(active), changes=len(operations),
                    change_counts={kind: sum(op["operation"] == kind for op in operations)
                                   for kind in ("add", "update", "delete")},
                    state_sha256=validation["snapshot_hashes"][str(step)]["sha256"],
                )
                for entry in changes_log:
                    log.append("operations.jsonl", entry)
                if failure:
                    unavailable[method] = failure
                    continue
                if hasattr(memory, "records"):
                    failure = log.operation(
                        "verify_state", lambda: verify_state(memory, active), method=method, step=step,
                        active_facts=len(active), state_sha256=validation["snapshot_hashes"][str(step)]["sha256"],
                    )
                    if failure:
                        unavailable[method] = failure
                        continue
                if method not in descriptions:
                    try:
                        descriptions[method] = memory.describe()
                        dump(output / "memory_configs.json", descriptions)
                        if "collection" in descriptions[method] and method == "vector":
                            dump(output / "backend_config.json", descriptions[method]["collection"])
                    except Exception as error:
                        log.error("describe_adapter", error, method=method, step=step)
                log.operation("warmup", lambda: memory.search("проверка", 1), method=method, step=step)
                log.append("resources.jsonl", {
                    "method": method, "step": step, "point": "after_warmup",
                    **sample(memory, methods[method], config.get("llm_pid") if llm is not None else None),
                })

            for query in (item for item in selected if item["at_step"] == step):
                base = {"query_id": query["id"], "group_id": query["group_id"], "step": step,
                        "type": query["type"], "query": query["text"]}
                contexts = {}
                for method in methods:
                    row, context = _retrieve(
                        memories.get(method), unavailable.get(method), query, {**base, "method": method, "phase": "retrieval"},
                        active, history, retrieval, log,
                    )
                    log.query(row)
                    contexts[method] = (context, row)
                if llm is not None:
                    oracle = query["evidence_sets"][0] if query["evidence_sets"] else []
                    oracle_context = [{"id": item.id, "text": item.text} for item in (history[key] for key in oracle)]
                    contexts = {"no_memory": ([], None), **contexts, "oracle": (oracle_context, None)}
                    for method, (context, retrieval_row) in contexts.items():
                        log.query(_generate(
                            llm, query, {**base, "method": method, "phase": "generation"},
                            context, retrieval_row, budget, log,
                        ))
            print(f"State {step}: {len(active)} active facts, {len(log.rows)} result rows", flush=True)
    except (Exception, KeyboardInterrupt) as error:
        fatal = True
        details = log.error(stage, error)
        dump(output / "failure.json", details)
    finally:
        for method, memory in memories.items():
            log.operation("close", memory.close, method=method)

    status = "failed" if fatal else "complete_with_errors" if log.error_count else "complete"
    summary = {
        "status": status, "pilot_only": manifest["pilot_only"], "queries": len(selected),
        "embedding": manifest["embedding"], "vector_engine": manifest["vector_engine"],
        "e5_revision": descriptions.get("vector", {}).get("embedding", {}).get("revision"),
        "generation_enabled": config.get("llm_model") is not None,
        "errors": log.error_count, "results": _summary(log.rows),
    }
    summary["by_type"] = {
        kind: _summary([row for row in log.rows if row["type"] == kind])
        for kind in sorted({row["type"] for row in log.rows})
    }
    summary["by_step"] = {
        step: _summary([row for row in log.rows if str(row["step"]) == step])
        for step in sorted({str(row["step"]) for row in log.rows}, key=int)
    }
    if identity is not None:
        summary["model"] = identity["resolved"]["model"]
    dump(output / "summary.json", summary)
    dump(output / "manifest.json", {**manifest, "status": status, "errors": log.error_count,
                                   "finished_at_utc": datetime.now(timezone.utc).isoformat()})
    if not fatal:
        pointer = "latest.json" if config.get("llm_model") is not None else "latest_retrieval.json"
        temporary = output_root / f".{run_id}_{pointer}"
        dump(temporary, {"path": display_path(output), "errors": log.error_count})
        temporary.replace(output_root / pointer)
    return RunOutcome(output, log.error_count)
