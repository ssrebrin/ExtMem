"""Versioned memory contract and adapters for text retrieval."""
from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from database import BM25Adapter, DatabaseAdapter, DatabaseRecord, QdrantAdapter, create_database_adapter

from .data import evidence_id
from .inventory import request_json


@dataclass(frozen=True)
class MemoryHit:
    evidence_ids: tuple[str, ...]
    score: float | None = None


class MemoryAdapter(Protocol):
    def initialize(self, facts: Sequence[dict], entities: Sequence[dict]) -> None: ...
    def apply_changes(self, operations: Sequence[dict]) -> None: ...
    def search(self, text: str, limit: int) -> Sequence[MemoryHit]: ...
    def describe(self) -> dict: ...
    def records(self) -> Sequence[tuple[str, str]]: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class Evidence:
    id: str
    fact_id: str
    version: int
    text: str

    @classmethod
    def from_fact(cls, fact: dict) -> Evidence:
        return cls(evidence_id(fact), fact["id"], fact["version"], fact["text"])


@dataclass(frozen=True)
class ResolvedHits:
    ids: list[str]
    context: list[dict[str, str]]
    stale_versions: list[str]
    deleted_facts: list[str]
    tied_hits: int


def resolve_hits(
    hits: Iterable[MemoryHit],
    active: dict[str, Evidence],
    history: dict[str, Evidence],
    limit: int,
) -> ResolvedHits:
    seen: set[str] = set()
    ids: list[str] = []
    context: list[dict[str, str]] = []
    stale_versions: list[str] = []
    deleted_facts: list[str] = []
    tied_hits = 0
    previous_score = None
    for hit in hits:
        if not hit.evidence_ids:
            raise ValueError("A memory hit must reference at least one evidence ID.")
        if hit.score is not None and hit.score == previous_score:
            tied_hits += 1
        previous_score = hit.score
        for identifier in hit.evidence_ids:
            if identifier in seen:
                continue
            evidence = history.get(identifier)
            if evidence is None:
                raise ValueError(f"Unknown evidence ID returned by memory: {identifier!r}.")
            seen.add(identifier)
            ids.append(identifier)
            current = active.get(evidence.fact_id)
            if current is None:
                deleted_facts.append(identifier)
            elif current.id != identifier:
                stale_versions.append(identifier)
            else:
                context.append({"id": evidence.id, "text": evidence.text})
            if len(ids) == limit:
                return ResolvedHits(ids, context, stale_versions, deleted_facts, tied_hits)
    return ResolvedHits(ids, context, stale_versions, deleted_facts, tied_hits)


class TextEncoder:
    def __init__(self, config: dict, mode: str) -> None:
        if mode not in ("e5", "nomic"):
            raise ValueError(f"Unknown text encoder {mode!r}.")
        self.mode = mode
        self.vector = config["vector"]
        self.ollama_url = config["llm"]["url"].rstrip("/")
        self.name = self.vector["model"] if mode == "e5" else "nomic-embed-text:latest"
        self.revision = None
        if mode == "e5":
            import torch
            from huggingface_hub.constants import HF_HUB_CACHE
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(self.vector["torch_threads"])
            directory = Path(HF_HUB_CACHE) / ("models--" + self.name.replace("/", "--")) / "snapshots"
            revisions = sorted(path for path in directory.glob("*") if path.is_dir())
            pinned = self.vector.get("revision")
            candidates = [path for path in revisions if not pinned or path.name == pinned]
            if not candidates:
                raise ValueError(f"Pinned embedding snapshot {self.name}@{pinned} is unavailable locally.")
            selected = candidates[-1]
            self.revision = selected.name
            self.model = SentenceTransformer(str(selected), local_files_only=True, device=self.vector["device"])

    def encode(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        import numpy as np

        if self.mode == "e5":
            key = "query_prefix" if query else "document_prefix"
            encoded = self.model.encode(
                [self.vector[key] + text for text in texts],
                normalize_embeddings=self.vector.get("normalize_embeddings", True),
                show_progress_bar=False,
            )
        else:
            prefix = "search_query: " if query else "search_document: "
            encoded = request_json(
                self.ollama_url + "/api/embed",
                {"model": self.name, "input": [prefix + text for text in texts]},
                180,
            ).get("embeddings")
        matrix = np.asarray(encoded, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(texts) or not matrix.shape[1] or not np.isfinite(matrix).all():
            raise ValueError("The encoder returned invalid embeddings.")
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        return matrix.tolist()


class TextMemory:
    """One record per evidence version, shared by BM25 and dense backends."""

    def __init__(self, backend: str, settings: dict, protocol: dict, name: str) -> None:
        self.backend = backend
        self.database: DatabaseAdapter | None = None
        self.connection = settings.get("db_url")
        self.index_name = name
        self.encoder = None
        if backend != "bm25":
            self.encoder = TextEncoder(protocol, settings.get("embedding", "e5"))
        if backend == "bm25":
            self.connection = self.connection or ":memory:"
        elif backend == "qdrant":
            self.connection = self.connection or protocol["vector"]["qdrant_url"]
        if backend != "exact_cosine_numpy":
            self.database = create_database_adapter(backend, self.connection, name)

        self.active: dict[str, Evidence] = {}
        self.vectors: dict[str, list[float]] = {}
        self.created = False

    def initialize(self, facts: Sequence[dict], entities: Sequence[dict]) -> None:
        added = [Evidence.from_fact(fact) for fact in facts]
        self._write({item.fact_id: item for item in added}, added)

    def apply_changes(self, operations: Sequence[dict]) -> None:
        pending = self.active.copy()
        changed = set()
        for operation in operations:
            fact_id = operation["fact_id"]
            changed.add(fact_id)
            if operation["operation"] == "delete":
                del pending[fact_id]
            else:
                pending[fact_id] = Evidence.from_fact(operation["fact"])
        added = [
            item for key, item in pending.items()
            if key in changed and self.active.get(key) != item
        ]
        self._write(pending, added)

    def _record_id(self, identifier: str) -> str:
        if self.backend == "qdrant":
            return str(uuid.uuid5(uuid.NAMESPACE_URL, identifier))
        return identifier

    def _write(self, pending: dict[str, Evidence], added: list[Evidence]) -> None:
        if self.encoder is not None:
            missing = list(dict.fromkeys(item.text for item in added if item.text not in self.vectors))
            for start in range(0, len(missing), 128):
                batch = missing[start:start + 128]
                self.vectors.update(zip(batch, self.encoder.encode(batch)))
        if self.database is not None:
            if not self.created and (pending or self.encoder is None):
                if self.database.dataset_exists():
                    raise ValueError(f"Experiment index {self.index_name!r} already exists.")
                dimension = len(self.vectors[added[0].text]) if self.encoder is not None else None
                self.database.initialize(dimension)
                self.created = True
            if self.created:
                for start in range(0, len(added), 128):
                    self.database.upsert([
                        DatabaseRecord(
                            self._record_id(item.id),
                            {"id": item.id, "text": item.text, "dataset_key": "canonical"},
                            self.vectors[item.text] if self.encoder is not None else None,
                        )
                        for item in added[start:start + 128]
                    ])
                retired = [self._record_id(item.id) for key, item in self.active.items() if pending.get(key) != item]
                if isinstance(self.database, (BM25Adapter, QdrantAdapter)):
                    self.database.delete_ids(retired)
                elif retired:
                    self.database.delete_stale("canonical", {self._record_id(item.id) for item in pending.values()})
        self.active = pending
        if self.encoder is not None and len(self.vectors) > len(pending):
            active_texts = {item.text for item in pending.values()}
            for text in self.vectors.keys() - active_texts:
                del self.vectors[text]

    def search(self, text: str, limit: int) -> list[MemoryHit]:
        if not self.created and self.database is not None:
            return []
        vector = self.encoder.encode([text], query=True)[0] if self.encoder is not None else None
        if self.database is not None:
            return [
                MemoryHit((hit.payload["id"],), hit.score)
                for hit in self.database.search(text, vector, limit)
            ]

        import numpy as np

        items = sorted(self.active.values(), key=lambda item: item.id)
        if not items:
            return []
        matrix = np.asarray([self.vectors[item.text] for item in items], dtype=np.float32)
        scores = matrix @ np.asarray(vector, dtype=np.float32)
        ranks = sorted(range(len(items)), key=lambda index: -float(scores[index]))[:limit]
        return [MemoryHit((items[index].id,), float(scores[index])) for index in ranks]

    def describe(self) -> dict:
        report = {"adapter": self.backend, "index_name": self.index_name, "connection": self.connection}
        if self.encoder is not None:
            report["embedding"] = {"model": self.encoder.name, "revision": self.encoder.revision}
        if isinstance(self.database, QdrantAdapter) and self.created:
            report["collection"] = self.database.collection_config()
        return report

    def records(self) -> list[tuple[str, str]]:
        if isinstance(self.database, (BM25Adapter, QdrantAdapter)):
            if not self.created:
                return []
            return [(row.payload["id"], row.payload["text"]) for row in self.database.records()]
        return [(item.id, item.text) for item in self.active.values()]

    def index_bytes(self) -> int | None:
        if isinstance(self.database, BM25Adapter):
            return self.database.index_bytes()
        if self.database is None:
            return sum(len(vector) * 4 for vector in self.vectors.values())
        return None

    def close(self) -> None:
        if self.database is not None:
            try:
                if self.created:
                    self.database.delete_dataset()
            finally:
                self.created = False
                self.database.close()


MemoryFactory = Callable[[dict, dict, str], MemoryAdapter]
_MEMORY_FACTORIES: dict[str, MemoryFactory] = {}


def register_memory_adapter(name: str, factory: MemoryFactory) -> None:
    _MEMORY_FACTORIES[name] = factory


def create_memory(settings: dict, protocol: dict, name: str) -> MemoryAdapter:
    adapter = settings["adapter"]
    if adapter in {"graph", "hierarchical", "structured"}:
        from .structured_memory import GraphMemory, HierarchicalMemory, StructuredMemory

        factories = {"graph": GraphMemory, "hierarchical": lambda: HierarchicalMemory(name),
                     "structured": StructuredMemory}
        return factories[adapter]()
    if adapter not in _MEMORY_FACTORIES:
        available = sorted({*_MEMORY_FACTORIES, "graph", "hierarchical", "structured"})
        raise ValueError(f"Unknown memory adapter {adapter!r}. Available: {', '.join(available)}.")
    return _MEMORY_FACTORIES[adapter](settings, protocol, name)


for _backend in ("bm25", "qdrant", "exact_cosine_numpy"):
    register_memory_adapter(
        _backend, lambda settings, protocol, name: TextMemory(settings["adapter"], settings, protocol, name),
    )
