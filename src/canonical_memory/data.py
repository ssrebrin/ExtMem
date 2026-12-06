from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any

VERSION = "1.0.0"
ABSTENTION = "Недостаточно данных."
PREDICATES = {
    "uses_database": ("entity", "использует базу данных"),
    "owned_by": ("entity", "сопровождается командой"),
    "led_by": ("entity", "возглавляется сотрудником"),
    "region": ("string", "размещается в регионе"),
    "language": ("string", "реализован на языке"),
    "retention_days": ("integer", "хранит журналы указанное число дней"),
    "uses_cache": ("entity", "использует кэш"),
    "phone": ("string", "имеет телефон"),
}


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def digest(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def evidence_id(fact: dict) -> str:
    return f"{fact['id']}@v{fact['version']}"


def snapshot(dataset: dict, step: int) -> dict[str, dict]:
    if type(step) is not int or not 0 <= step <= len(dataset["events"]):
        raise ValueError(f"Invalid snapshot step: {step}")
    active = {fact["id"]: copy.deepcopy(fact) for fact in dataset["facts"]}
    for event in dataset["events"][:step]:
        for change in event["operations"]:
            fact_id, operation = change["fact_id"], change["operation"]
            if operation == "add":
                if fact_id in active:
                    raise ValueError("An add event cannot replace an active fact.")
                active[fact_id] = copy.deepcopy(change["fact"])
            elif operation == "update":
                if fact_id not in active or change["fact"]["version"] != active[fact_id]["version"] + 1:
                    raise ValueError("An update must increment the active fact version by one.")
                if any(active[fact_id][key] != change["fact"][key] for key in ("subject", "predicate")):
                    raise ValueError("An update cannot change the logical fact slot.")
                active[fact_id] = copy.deepcopy(change["fact"])
            elif operation == "delete":
                if fact_id not in active:
                    raise ValueError("A delete event must target an active fact.")
                del active[fact_id]
            else:
                raise ValueError(f"Unknown operation: {operation}")
    return active


def resolve(dataset: dict, active: dict[str, dict], lookup: dict) -> tuple[list[str], list[str]]:
    """Evaluator only. This function and lookup plans must never be used by a retriever."""
    entities = {entity["id"]: entity for entity in dataset["entities"]}
    subject = lookup["subject"]
    evidence = []
    for position, predicate in enumerate(lookup["predicates"]):
        matches = [f for f in active.values() if f["subject"] == subject and f["predicate"] == predicate]
        if not matches:
            return [ABSTENTION], []
        if len(matches) != 1:
            raise ValueError("The controlled dataset requires functional predicates.")
        fact = matches[0]
        evidence.append(evidence_id(fact))
        obj = fact["object"]
        if position + 1 < len(lookup["predicates"]):
            if obj["kind"] != "entity":
                raise ValueError("An intermediate hop must point to an entity.")
            subject = obj["value"]
        else:
            value = entities[obj["value"]]["name"] if obj["kind"] == "entity" else str(obj["value"])
            return [value], evidence
    raise ValueError("A lookup must contain at least one predicate.")


def documents(active: dict[str, dict]) -> list[dict]:
    return [{"id": evidence_id(f), "text": f["text"], "fact_id": f["id"], "version": f["version"]}
            for f in sorted(active.values(), key=lambda f: f["id"])]


def representations(dataset: dict, step: int) -> dict[str, dict]:
    """Logical import payloads, not implementations of five storage engines."""
    active = snapshot(dataset, step)
    facts = sorted(active.values(), key=lambda f: f["id"])
    docs = documents(active)
    graph = {"entities": dataset["entities"], "facts": facts}
    # The same entity directory and text are available to all representations.
    tree: dict[str, list] = {}
    for fact in facts:
        tree.setdefault(fact["group_id"], []).append(fact)
    return {
        "lexical": {"entities": dataset["entities"], "documents": docs},
        "vector": {"entities": dataset["entities"], "documents": docs},
        "graph": graph,
        "hierarchical": {"entities": dataset["entities"], "root": {"groups": tree}},
        "structured": {"entities": dataset["entities"], "facts": facts},
    }


def representation_evidence(payload: dict, method: str) -> dict[str, str]:
    if method in {"lexical", "vector"}:
        return {d["id"]: d["text"] for d in payload["documents"]}
    if method == "hierarchical":
        facts = [f for group in payload["root"]["groups"].values() for f in group]
    else:
        facts = payload["facts"]
    return {evidence_id(f): f["text"] for f in facts}


def generate(split: str, groups: int, seed: int = 42, query_groups: int = 50) -> dict:
    if split not in {"smoke", "dev", "test"} or groups < 1 or query_groups < 1:
        raise ValueError("Invalid split or size.")
    # Per-group PRNG makes smaller corpora exact prefixes of larger corpora.
    entities: list[dict] = [
        {"id": "db_pg", "name": "PostgreSQL", "type": "database"},
        {"id": "db_mysql", "name": "MySQL", "type": "database"},
        {"id": "db_mongo", "name": "MongoDB", "type": "database"},
        {"id": "cache_redis", "name": "Redis", "type": "cache"},
    ]
    facts: list[dict] = []
    names: dict[str, str] = {e["id"]: e["name"] for e in entities}
    group_ids = []
    for index in range(groups):
        group = f"{split}_g{index:04d}"
        group_ids.append(group)
        rng = random.Random(f"{seed}:{split}:{index}")
        service, team, person = [f"{group}_{kind}" for kind in ("service", "team", "person")]
        for entity_id, kind, prefix in [(service, "service", "Сервис"), (team, "team", "Команда"), (person, "person", "Сотрудник")]:
            # Names are not derived from shared numeric coordinates of related entities.
            name = f"{prefix} {split.upper()}-{rng.randrange(10**10, 10**11)}"
            names[entity_id] = name
            entities.append({"id": entity_id, "name": name, "type": kind})
        specifications = [
            (service, "uses_database", rng.choice(["db_pg", "db_mysql", "db_mongo"])),
            (service, "owned_by", team),
            (team, "led_by", person),
            (service, "region", rng.choice(["Новосибирск", "Казань", "Самара", "Омск"])),
            (service, "language", rng.choice(["Python", "Go", "Java", "Rust"])),
            (service, "retention_days", rng.choice([7, 14, 30, 60, 90])),
        ]
        for subject, predicate, value in specifications:
            kind, phrase = PREDICATES[predicate]
            label = names[value] if kind == "entity" else str(value)
            facts.append({"id": f"{group}_{predicate}", "version": 1, "group_id": group,
                          "subject": subject, "predicate": predicate, "object": {"kind": kind, "value": value},
                          "valid_from": 0, "text": f"{names[subject]} {phrase} {label}."})
    dataset = {"format_version": VERSION, "dataset_id": f"controlled-{split}-{groups}-v1",
               "metadata": {"split": split, "seed": seed, "groups": groups,
                            "language": "ru", "origin": "project_generated", "license": "not_assigned"},
               "entities": entities, "facts": facts, "events": [], "queries": []}
    selected_groups = group_ids[:min(groups, query_groups)]
    dataset["events"] = [{"id": f"event_{step}", "step": step, "operations": []} for step in range(1, 6)]
    facts_by_id = {f["id"]: f for f in facts}
    for group in selected_groups:
        initial_db = facts_by_id[f"{group}_uses_database"]
        alternatives = [value for value in ("db_pg", "db_mysql", "db_mongo") if value != initial_db["object"]["value"]]
        cache = {"id": f"{group}_uses_cache", "version": 1, "group_id": group,
                 "subject": f"{group}_service", "predicate": "uses_cache",
                 "object": {"kind": "entity", "value": "cache_redis"}, "valid_from": 1,
                 "text": f"{names[f'{group}_service']} использует кэш Redis."}
        update = copy.deepcopy(initial_db)
        update.update(version=2, valid_from=2, object={"kind": "entity", "value": alternatives[0]},
                      text=f"{names[initial_db['subject']]} использует базу данных {names[alternatives[0]]}.")
        replacement = copy.deepcopy(update)
        replacement.update(version=3, valid_from=4, object={"kind": "entity", "value": alternatives[1]},
                           text=f"{names[initial_db['subject']]} использует базу данных {names[alternatives[1]]}.")
        operations = [
            {"operation": "add", "fact_id": cache["id"], "fact": cache},
            {"operation": "update", "fact_id": update["id"], "fact": update},
            {"operation": "delete", "fact_id": f"{group}_region"},
            {"operation": "update", "fact_id": replacement["id"], "fact": replacement},
            {"operation": "delete", "fact_id": cache["id"]},
        ]
        for event, operation in zip(dataset["events"], operations):
            event["operations"].append(operation)
    states = {step: snapshot(dataset, step) for step in range(6)}

    def question(group: str, step: int, kind: str, text: str, predicates: list[str]) -> None:
        lookup = {"subject": f"{group}_service", "predicates": predicates}
        answers, evidence = resolve(dataset, states[step], lookup)
        dataset["queries"].append({"id": f"{group}_s{step}_{kind}", "group_id": group,
                                    "at_step": step, "type": kind, "text": text, "lookup": lookup,
                                    "answerable": bool(evidence), "answers": answers,
                                    "evidence_sets": [evidence] if evidence else []})

    for group in selected_groups:
        service_name = names[f"{group}_service"]
        for kind, text, predicates in [
            ("direct", f"Какую базу данных использует {service_name}?", ["uses_database"]),
            ("paraphrase", f"В какой СУБД {service_name} хранит данные?", ["uses_database"]),
            ("multi_hop", f"Кто руководит командой, которая сопровождает {service_name}?", ["owned_by", "led_by"]),
            ("negative", f"Какой телефон указан для {service_name}?", ["phone"]),
            ("region", f"В каком регионе размещается {service_name}?", ["region"]),
            ("numeric", f"Сколько дней {service_name} хранит журналы? Ответь числом.", ["retention_days"]),
        ]:
            question(group, 0, kind, text, predicates)
    for group in selected_groups:
        service_name = names[f"{group}_service"]
        for step in range(1, 6):
            for kind, text, predicates in [
                ("current_database", f"Какую базу данных сейчас использует {service_name}?", ["uses_database"]),
                ("current_cache", f"Какой кэш сейчас использует {service_name}?", ["uses_cache"]),
                ("current_region", f"В каком регионе сейчас размещается {service_name}?", ["region"]),
            ]:
                question(group, step, kind, text, predicates)
    return dataset


def validate(dataset: dict) -> dict:
    """Validate referential integrity, event semantics, gold and five lossless exports."""
    if dataset.get("format_version") != VERSION:
        raise ValueError("Unsupported dataset version.")
    for field in ("entities", "facts", "queries", "events"):
        if not isinstance(dataset.get(field), list):
            raise ValueError(f"{field} must be a list.")
        ids = [item["id"] for item in dataset[field]]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate IDs in {field}.")
    entity_ids = {e["id"] for e in dataset["entities"]}
    names = {e["id"]: e["name"] for e in dataset["entities"]}
    if any(f["version"] != 1 or f["valid_from"] != 0 for f in dataset["facts"]):
        raise ValueError("Initial facts must have version 1 and valid_from=0.")
    all_facts = dataset["facts"] + [op["fact"] for e in dataset["events"] for op in e["operations"] if "fact" in op]
    if len({evidence_id(fact) for fact in all_facts}) != len(all_facts):
        raise ValueError("Evidence IDs must be unique across the complete fact history.")
    for fact in all_facts:
        if fact["subject"] not in entity_ids or fact["predicate"] not in PREDICATES:
            raise ValueError("Unknown fact subject or predicate.")
        obj = fact["object"]
        expected_kind = PREDICATES[fact["predicate"]][0]
        if obj["kind"] != expected_kind:
            raise ValueError("Predicate/object type mismatch.")
        if obj["kind"] == "entity" and obj["value"] not in entity_ids:
            raise ValueError("Unknown object entity.")
        if obj["kind"] == "integer" and type(obj["value"]) is not int:
            raise ValueError("Expected an integer literal.")
        if obj["kind"] in {"entity", "string"} and not isinstance(obj["value"], str):
            raise ValueError("Expected a string value.")
        if type(fact["version"]) is not int or fact["version"] < 1 or not fact["text"].strip():
            raise ValueError("Invalid fact version or text.")
        value = names[obj["value"]] if obj["kind"] == "entity" else str(obj["value"])
        expected_text = f"{names[fact['subject']]} {PREDICATES[fact['predicate']][1]} {value}."
        if fact["text"] != expected_text:
            raise ValueError("Text and structured fact disagree.")
    for step, event in enumerate(dataset["events"], 1):
        if event["step"] != step:
            raise ValueError("Invalid event order or fact reference.")
        targets = [change["fact_id"] for change in event["operations"]]
        if len(targets) != len(set(targets)):
            raise ValueError("A batch may only change each logical fact once.")
        for change in event["operations"]:
            if "fact" in change and (change["fact_id"] != change["fact"]["id"] or change["fact"]["valid_from"] != step):
                raise ValueError("Invalid event order or fact reference.")
            if change["operation"] == "add" and change["fact"]["version"] != 1:
                raise ValueError("An added fact must start at version 1.")
    snapshot_hashes = {}
    for step in range(len(dataset["events"]) + 1):
        active = snapshot(dataset, step)
        slots = [(f["subject"], f["predicate"]) for f in active.values()]
        if len(slots) != len(set(slots)):
            raise ValueError("Multiple active values in a functional fact slot.")
        expected = {evidence_id(f): f["text"] for f in active.values()}
        for method, payload in representations(dataset, step).items():
            if representation_evidence(payload, method) != expected:
                raise ValueError(f"Lossy {method} representation at step {step}.")
        snapshot_hashes[str(step)] = {"active_facts": len(active), "sha256": digest(active)}
    states = {step: snapshot(dataset, step) for step in range(len(dataset["events"]) + 1)}
    for query in dataset["queries"]:
        answers, evidence = resolve(dataset, states[query["at_step"]], query["lookup"])
        if query["answers"] != answers or query["evidence_sets"] != ([evidence] if evidence else []) or query["answerable"] != bool(evidence):
            raise ValueError(f"Incorrect ground truth: {query['id']}")
    return {"dataset_id": dataset["dataset_id"], "entities": len(dataset["entities"]),
            "initial_facts": len(dataset["facts"]), "events": len(dataset["events"]),
            "queries": len(dataset["queries"]), "snapshot_hashes": snapshot_hashes,
            "content_sha256": digest(dataset), "five_representations_lossless": True}


def export(dataset: dict, directory: Path) -> dict:
    report = validate(dataset)
    dump(directory / "dataset.json", dataset)
    dump(directory / "validation.json", report)
    public = [{key: q[key] for key in ("id", "group_id", "at_step", "text")} for q in dataset["queries"]]
    # Files are separate by design: the runner must not pass gold fields to a backend.
    jsonl(directory / "queries.public.jsonl", public)
    jsonl(directory / "queries.gold.jsonl", dataset["queries"])
    for method, payload in representations(dataset, 0).items():
        dump(directory / "representations" / f"{method}.json", payload)
    jsonl(directory / "events.jsonl", dataset["events"])
    # Compatibility with the old experiment.py for the initial snapshot only.
    jsonl_docs = [{"id": d["id"], "text": d["text"]} for d in documents(snapshot(dataset, 0))]
    dump(directory / "legacy" / "facts.json", jsonl_docs)
    dump(directory / "legacy" / "queries.json", [
        {"id": q["id"], "query": q["text"], "type": q["type"],
         "expected_ids": q["evidence_sets"][0] if q["evidence_sets"] else [], "expected_answer": q["answers"][0]}
        for q in dataset["queries"] if q["at_step"] == 0])
    return report
