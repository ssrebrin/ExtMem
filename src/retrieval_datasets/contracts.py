"""Data passed from corpus loaders to the retrieval benchmark."""
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    scope_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    group: str
    scope_id: str | None = None
    report_fields: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalDataset:
    documents: list[Document]
    queries: list[Query]
    relevance: dict[str, tuple[str, ...]]
    result_group_field: str | None = None
    candidate_multiplier: int = 1
