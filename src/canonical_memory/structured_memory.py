"""Graph, relational and hierarchical memory on the canonical dataset."""
from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence

from database import BM25Adapter, DatabaseRecord

from .data import evidence_id
from .memory import MemoryHit


class EntityNames:
    def __init__(self, entities: Sequence[dict]) -> None:
        self.ids = {entity["name"].casefold(): entity["id"] for entity in entities}
        if len(self.ids) != len(entities):
            raise ValueError("Text routing requires unique entity names.")
        names = sorted(self.ids, key=lambda name: (-len(name), name))
        self.pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)") if names else None

    def find(self, question: str) -> str | None:
        match = self.pattern.search(question.casefold()) if self.pattern else None
        return self.ids[match[0]] if match else None


ROUTES = tuple((re.compile(pattern), route) for pattern, route in (
    (r"\bкто\s+руководит\s+командой\b", ("owned_by", "led_by")),
    (r"\b(?:баз\w*\s+данных|субд)\b", ("uses_database",)),
    (r"\bрегион\w*\b", ("region",)),
    (r"\bк[эе]ш\w*\b", ("uses_cache",)),
    (r"\b(?:дней|журнал\w*)\b", ("retention_days",)),
    (r"\bтелефон\w*\b", ("phone",)),
))


class RoutedMemory:
    def search(self, text: str, limit: int) -> list[MemoryHit]:
        subject = self.names.find(text)
        route = next((route for pattern, route in ROUTES if pattern.search(text.casefold())), ())
        if subject is None or not route:
            self.search_status = "entity_not_recognized" if subject is None else "template_not_recognized"
            return []
        ids = self.follow(subject, route)
        self.search_status = "matched" if ids else "fact_not_found"
        return [MemoryHit(ids)] if ids else []


class GraphMemory(RoutedMemory):
    """Outgoing edges keyed by entity and predicate; literals act as terminal attributes."""

    def initialize(self, facts: Sequence[dict], entities: Sequence[dict]) -> None:
        self.names = EntityNames(entities)
        self.outgoing: dict[str, dict[str, dict]] = {}
        self.locations: dict[str, tuple[str, str]] = {}
        for fact in facts:
            self.put(fact)

    def put(self, fact: dict) -> None:
        subject, predicate = fact["subject"], fact["predicate"]
        self.outgoing.setdefault(subject, {})[predicate] = fact
        self.locations[fact["id"]] = subject, predicate

    def apply_changes(self, operations: Sequence[dict]) -> None:
        for operation in operations:
            if operation["operation"] == "delete":
                subject, predicate = self.locations.pop(operation["fact_id"])
                del self.outgoing[subject][predicate]
            else:
                self.put(operation["fact"])

    def follow(self, subject: str, route: tuple[str, ...]) -> tuple[str, ...]:
        ids = []
        for index, predicate in enumerate(route):
            edge = self.outgoing.get(subject, {}).get(predicate)
            if edge is None:
                return ()
            ids.append(evidence_id(edge))
            if index < len(route) - 1:
                if edge["object"]["kind"] != "entity":
                    return ()
                subject = edge["object"]["value"]
        return tuple(ids)

    def records(self) -> list[tuple[str, str]]:
        return [(evidence_id(fact), fact["text"]) for edges in self.outgoing.values() for fact in edges.values()]

    def describe(self) -> dict:
        return {"adapter": "graph", "engine": "python_adjacency", "max_hops": 2, "routing": "canonical_v1"}

    def close(self) -> None:
        if hasattr(self, "outgoing"):
            self.outgoing.clear()
            self.locations.clear()


class StructuredMemory(RoutedMemory):
    """Typed relations queried by a parameterized lookup or join."""

    def __init__(self) -> None:
        self.database = sqlite3.connect(":memory:")
        self.database.execute("PRAGMA foreign_keys = ON")
        self.database.executescript("""
            CREATE TABLE entities (
                id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, kind TEXT NOT NULL
            ) STRICT;
            CREATE TABLE facts (
                id TEXT PRIMARY KEY, evidence TEXT NOT NULL, subject TEXT NOT NULL REFERENCES entities(id),
                predicate TEXT NOT NULL, entity_value TEXT REFERENCES entities(id),
                text_value TEXT, int_value INTEGER, source_text TEXT NOT NULL,
                UNIQUE(subject, predicate),
                CHECK ((entity_value IS NOT NULL) + (text_value IS NOT NULL) + (int_value IS NOT NULL) = 1)
            ) STRICT;
        """)

    def put(self, facts: Sequence[dict]) -> None:
        rows = []
        for fact in facts:
            kind, value = fact["object"]["kind"], fact["object"]["value"]
            values = tuple(value if kind == target else None for target in ("entity", "string", "integer"))
            rows.append((fact["id"], evidence_id(fact), fact["subject"], fact["predicate"], *values, fact["text"]))
        self.database.executemany("""
            INSERT INTO facts VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET evidence=excluded.evidence, subject=excluded.subject,
                predicate=excluded.predicate, entity_value=excluded.entity_value,
                text_value=excluded.text_value, int_value=excluded.int_value, source_text=excluded.source_text
        """, rows)

    def initialize(self, facts: Sequence[dict], entities: Sequence[dict]) -> None:
        self.names = EntityNames(entities)
        with self.database:
            self.database.executemany("INSERT INTO entities VALUES (?, ?, ?)", (
                (entity["id"], entity["name"], entity["type"]) for entity in entities
            ))
            self.put(facts)

    def apply_changes(self, operations: Sequence[dict]) -> None:
        with self.database:
            for operation in operations:
                if operation["operation"] == "delete":
                    self.database.execute("DELETE FROM facts WHERE id = ?", (operation["fact_id"],))
                else:
                    self.put([operation["fact"]])

    def follow(self, subject: str, route: tuple[str, ...]) -> tuple[str, ...]:
        if len(route) == 1:
            row = self.database.execute(
                "SELECT evidence FROM facts WHERE subject = ? AND predicate = ?", (subject, route[0]),
            ).fetchone()
        else:
            row = self.database.execute("""
                SELECT first.evidence, second.evidence
                FROM facts AS first
                JOIN facts AS second ON second.subject = first.entity_value
                WHERE first.subject = ? AND first.predicate = ? AND second.predicate = ?
            """, (subject, *route)).fetchone()
        return row or ()

    def records(self) -> list[tuple[str, str]]:
        return self.database.execute("SELECT evidence, source_text FROM facts").fetchall()

    def index_bytes(self) -> int:
        return len(self.database.serialize())

    def describe(self) -> dict:
        return {"adapter": "structured", "engine": "sqlite_strict", "sqlite_version": sqlite3.sqlite_version,
                "routing": "canonical_v1"}

    def close(self) -> None:
        self.database.close()


class HierarchicalMemory:
    """A root of service branches with one searchable leaf per active fact."""

    def __init__(self, name: str) -> None:
        self.database = BM25Adapter(":memory:", name)
        self.database.initialize()
        self.branches: dict[str, dict[str, str]] = {}
        self.entity_paths: dict[str, set[str]] = {}
        self.locations: dict[str, str] = {}

    def put(self, facts: Sequence[dict]) -> None:
        records = []
        for fact in facts:
            branch, key, identifier = fact["group_id"], fact["id"], evidence_id(fact)
            self.branches.setdefault(branch, {})[key] = identifier
            self.locations[key] = branch
            self.entity_paths.setdefault(fact["subject"], set()).add(branch)
            obj = fact["object"]
            if obj["kind"] == "entity" and obj["value"] in self.group_entities:
                self.entity_paths.setdefault(obj["value"], set()).add(branch)
            records.append(DatabaseRecord(identifier, {"text": fact["text"], "scope_id": branch}))
        self.database.upsert(records)

    def initialize(self, facts: Sequence[dict], entities: Sequence[dict]) -> None:
        self.names = EntityNames(entities)
        self.group_entities = {entity["id"] for entity in entities if entity["type"] in {"service", "team", "person"}}
        self.put(facts)

    def apply_changes(self, operations: Sequence[dict]) -> None:
        added, retired = [], []
        for operation in operations:
            key = operation["fact_id"]
            if operation["operation"] != "add":
                branch = self.locations.pop(key)
                retired.append(self.branches[branch].pop(key))
            if operation["operation"] != "delete":
                added.append(operation["fact"])
        if added:
            self.put(added)
        self.database.delete_ids(retired)

    def search(self, text: str, limit: int) -> list[MemoryHit]:
        paths = self.entity_paths.get(self.names.find(text), set())
        scope = next(iter(paths)) if len(paths) == 1 else None
        self.search_status = "branch" if scope is not None else "all_leaves"
        return [MemoryHit((hit.id,), hit.score) for hit in self.database.search(text, None, limit, scope_id=scope)]

    def records(self) -> list[tuple[str, str]]:
        rows = self.database.records()
        expected = {(identifier, branch) for branch, leaves in self.branches.items() for identifier in leaves.values()}
        if {(row.id, row.payload["scope_id"]) for row in rows} != expected:
            raise ValueError("Tree leaves and searchable records disagree.")
        return [(row.id, row.payload["text"]) for row in rows]

    def index_bytes(self) -> int:
        return self.database.index_bytes()

    def describe(self) -> dict:
        return {"adapter": "hierarchical", "engine": "python_tree_sqlite_bm25", "branches": len(self.branches),
                "levels": ["root", "service_group", "fact"]}

    def close(self) -> None:
        self.database.close()
