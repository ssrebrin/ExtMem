from __future__ import annotations

"""Common database adapter contract for document writes and scored searches."""

import json
import math
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence
from project_paths import BM25_DATABASE


QDRANT_URL = "http://127.0.0.1:6333"
BM25_DATABASE_PATH = BM25_DATABASE


def default_database_url(backend: str) -> str:
    if backend.strip().lower() == "qdrant":
        return QDRANT_URL
    if backend.strip().lower() == "bm25":
        return str(BM25_DATABASE_PATH)
    available = ", ".join(sorted(_ADAPTER_FACTORIES))
    raise ValueError(f"Unsupported database adapter '{backend}'. Available adapters: {available}")


@dataclass(frozen=True)
class DatabaseRecord:
    id: str
    payload: dict
    vector: list[float] | None = None


@dataclass(frozen=True)
class SearchHit:
    id: str
    score: float
    payload: dict


class DatabaseConnectionError(RuntimeError):
    pass


def group_search_hits(hits: Sequence[SearchHit], field: str, limit: int) -> list[SearchHit]:
    """Keep the highest-scoring hit for each value of a payload field."""
    best_by_value: dict[str, SearchHit] = {}
    for hit in hits:
        value = hit.payload.get(field)
        if value is None:
            continue
        key = str(value)
        previous = best_by_value.get(key)
        if previous is None or hit.score > previous.score:
            best_by_value[key] = hit
    return sorted(best_by_value.values(), key=lambda hit: hit.score, reverse=True)[:limit]


class DatabaseAdapter(Protocol):
    @property
    def requires_embeddings(self) -> bool: ...

    def dataset_exists(self) -> bool: ...

    def initialize(self, vector_size: int | None = None) -> None: ...

    def upsert(self, records: Sequence[DatabaseRecord]) -> None: ...

    def delete_stale(self, dataset_key: str, keep_ids: set[str]) -> None: ...

    def delete_dataset(self) -> None: ...

    def search(
        self,
        query: str,
        vector: list[float] | None,
        limit: int,
        *,
        scope_id: str | None = None,
    ) -> list[SearchHit]: ...

    def close(self) -> None: ...


AdapterFactory = Callable[[str, str], DatabaseAdapter]
_ADAPTER_FACTORIES: dict[str, AdapterFactory] = {}


def register_database_adapter(name: str, factory: AdapterFactory) -> None:
    normalized_name = name.strip().lower()
    if not normalized_name:
        raise ValueError("Database adapter name must not be empty.")
    _ADAPTER_FACTORIES[normalized_name] = factory


def create_database_adapter(
    backend: str,
    connection: str,
    dataset_name: str,
) -> DatabaseAdapter:
    normalized_backend = backend.strip().lower()
    try:
        factory = _ADAPTER_FACTORIES[normalized_backend]
    except KeyError as error:
        available = ", ".join(sorted(_ADAPTER_FACTORIES))
        raise ValueError(
            f"Unsupported database adapter '{backend}'. Available adapters: {available}"
        ) from error
    return factory(connection, dataset_name)


class QdrantAdapter:
    def __init__(self, connection: str, dataset_name: str) -> None:
        from qdrant_client import QdrantClient

        self._connection = connection
        self._client = QdrantClient(url=connection)
        self._collection_name = dataset_name

    @property
    def requires_embeddings(self) -> bool:
        return True

    def dataset_exists(self) -> bool:
        from qdrant_client.http.exceptions import ApiException

        try:
            return self._client.collection_exists(self._collection_name)
        except ApiException as error:
            raise DatabaseConnectionError(
                f"Не удалось подключиться к Qdrant по адресу {self._connection}. "
                "Проверьте, что Docker Desktop запущен и контейнер Qdrant работает "
                "(docker start extmem-qdrant для контейнера из README), а порт 6333 доступен."
            ) from error

    def initialize(self, vector_size: int | None = None) -> None:
        from qdrant_client import models

        if vector_size is None:
            raise ValueError("Qdrant requires a vector size to create a collection.")
        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    def upsert(self, records: Sequence[DatabaseRecord]) -> None:
        from qdrant_client import models

        points = []
        for record in records:
            if record.vector is None:
                raise ValueError("Qdrant records must include an embedding vector.")
            points.append(models.PointStruct(
                id=record.id,
                vector=record.vector,
                payload=record.payload,
            ))
        if points:
            self._client.upsert(
                collection_name=self._collection_name,
                points=points,
                wait=True,
            )

    def delete_stale(self, dataset_key: str, keep_ids: set[str]) -> None:
        from qdrant_client import models

        dataset_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="dataset_key",
                    match=models.MatchValue(value=dataset_key),
                )
            ]
        )
        stale_ids = []
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self._collection_name,
                scroll_filter=dataset_filter,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            stale_ids.extend(point.id for point in points if str(point.id) not in keep_ids)
            if offset is None:
                break

        self.delete_ids(stale_ids)

    def delete_ids(self, ids: Sequence[str | int]) -> None:
        from qdrant_client import models

        if ids:
            self._client.delete(
                collection_name=self._collection_name,
                points_selector=models.PointIdsList(points=list(ids)),
                wait=True,
            )

    def records(self) -> list[DatabaseRecord]:
        records = []
        offset = None
        while True:
            points, offset = self._client.scroll(
                self._collection_name, offset=offset, limit=256, with_payload=True, with_vectors=False,
            )
            records.extend(DatabaseRecord(str(point.id), point.payload or {}) for point in points)
            if offset is None:
                return records

    def search(
        self,
        query: str,
        vector: list[float] | None,
        limit: int,
        *,
        scope_id: str | None = None,
    ) -> list[SearchHit]:
        from qdrant_client import models

        if vector is None:
            raise ValueError("Qdrant search requires a query embedding.")
        query_filter = None
        if scope_id is not None:
            query_filter = models.Filter(must=[
                models.FieldCondition(key="scope_id", match=models.MatchValue(value=scope_id)),
            ])
        response = self._client.query_points(
            collection_name=self._collection_name,
            query=vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return [
            SearchHit(
                id=str(point.id),
                score=float(point.score),
                payload=point.payload or {},
            )
            for point in response.points
        ]

    def delete_dataset(self) -> None:
        self._client.delete_collection(collection_name=self._collection_name)

    def collection_config(self) -> dict:
        return self._client.get_collection(self._collection_name).model_dump(mode="json")

    def close(self) -> None:
        self._client.close()


register_database_adapter(
    "qdrant",
    lambda connection, dataset: QdrantAdapter(connection, dataset),
)


class BM25Adapter:
    _TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
    _K1 = 1.5
    _B = 0.75

    def __init__(self, connection: str, dataset_name: str) -> None:
        if connection == ":memory:":
            database_path = connection
        else:
            database_path = str(Path(connection).expanduser().resolve())
            Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(database_path)
        self._dataset_name = dataset_name

    @property
    def requires_embeddings(self) -> bool:
        return False

    def dataset_exists(self) -> bool:
        row = self._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'documents'"
        ).fetchone()
        if row is None:
            return False
        row = self._connection.execute(
            "SELECT 1 FROM documents WHERE dataset = ? LIMIT 1",
            (self._dataset_name,),
        ).fetchone()
        return row is not None

    def initialize(self, vector_size: int | None = None) -> None:
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                dataset TEXT NOT NULL,
                dataset_key TEXT NOT NULL,
                id TEXT NOT NULL,
                text TEXT NOT NULL,
                payload TEXT NOT NULL,
                PRIMARY KEY (dataset, id)
            )
            """
        )
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_documents_dataset ON documents(dataset)"
        )
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_documents_scope "
            "ON documents(dataset, json_extract(payload, '$.scope_id'))"
        )
        self._connection.commit()

    def upsert(self, records: Sequence[DatabaseRecord]) -> None:
        rows = []
        for record in records:
            text = record.payload.get("text")
            if not isinstance(text, str):
                raise ValueError(f"BM25 record {record.id} must contain text in its payload.")
            rows.append((
                self._dataset_name,
                str(record.payload.get("dataset_key", "")),
                record.id,
                text,
                json.dumps(record.payload, ensure_ascii=False),
            ))
        self._connection.executemany(
            """
            INSERT INTO documents (dataset, dataset_key, id, text, payload)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(dataset, id) DO UPDATE SET
                dataset_key = excluded.dataset_key,
                text = excluded.text,
                payload = excluded.payload
            """,
            rows,
        )
        self._connection.commit()

    def delete_stale(self, dataset_key: str, keep_ids: set[str]) -> None:
        rows = self._connection.execute(
            "SELECT id FROM documents WHERE dataset = ? AND dataset_key = ?",
            (self._dataset_name, dataset_key),
        ).fetchall()
        stale_ids = [
            (self._dataset_name, dataset_key, row[0])
            for row in rows
            if row[0] not in keep_ids
        ]
        self._connection.executemany(
            "DELETE FROM documents WHERE dataset = ? AND dataset_key = ? AND id = ?",
            stale_ids,
        )
        self._connection.commit()

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        return [token.casefold() for token in cls._TOKEN_PATTERN.findall(text)]

    def delete_ids(self, ids: Sequence[str]) -> None:
        if ids:
            with self._connection:
                self._connection.executemany(
                    "DELETE FROM documents WHERE dataset = ? AND id = ?",
                    ((self._dataset_name, identifier) for identifier in ids),
                )

    def records(self) -> list[DatabaseRecord]:
        rows = self._connection.execute(
            "SELECT id, payload FROM documents WHERE dataset = ?", (self._dataset_name,),
        )
        return [DatabaseRecord(identifier, json.loads(payload)) for identifier, payload in rows]

    def index_bytes(self) -> int:
        page_count = self._connection.execute("PRAGMA page_count").fetchone()[0]
        page_size = self._connection.execute("PRAGMA page_size").fetchone()[0]
        return page_count * page_size

    def search(
        self,
        query: str,
        vector: list[float] | None,
        limit: int,
        *,
        scope_id: str | None = None,
    ) -> list[SearchHit]:
        if limit < 1:
            raise ValueError("Search limit must be at least 1.")
        query_terms = set(self._tokenize(query))
        if not query_terms:
            return []

        sql = "SELECT id, text, payload FROM documents WHERE dataset = ?"
        parameters = (self._dataset_name,)
        if scope_id is not None:
            sql += " AND json_extract(payload, '$.scope_id') = ?"
            parameters += (scope_id,)
        rows = self._connection.execute(sql, parameters).fetchall()
        if not rows:
            return []

        documents = [self._tokenize(row[1]) for row in rows]
        document_count = len(documents)
        average_length = sum(map(len, documents)) / document_count
        if average_length == 0:
            return []

        document_frequency = {
            term: sum(term in set(tokens) for tokens in documents)
            for term in query_terms
        }
        scored_hits = []
        for row, tokens in zip(rows, documents):
            frequencies: dict[str, int] = {}
            for token in tokens:
                if token in query_terms:
                    frequencies[token] = frequencies.get(token, 0) + 1
            score = 0.0
            for term, term_frequency in frequencies.items():
                frequency = document_frequency[term]
                inverse_document_frequency = math.log(
                    1 + (document_count - frequency + 0.5) / (frequency + 0.5)
                )
                length_normalization = self._K1 * (
                    1 - self._B + self._B * len(tokens) / average_length
                )
                score += inverse_document_frequency * (
                    term_frequency * (self._K1 + 1)
                    / (term_frequency + length_normalization)
                )
            if score > 0:
                scored_hits.append(SearchHit(
                    id=row[0],
                    score=score,
                    payload=json.loads(row[2]),
                ))

        scored_hits.sort(key=lambda hit: (-hit.score, hit.id))
        return scored_hits[:limit]

    def delete_dataset(self) -> None:
        self._connection.execute("DELETE FROM documents WHERE dataset = ?", (self._dataset_name,))
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()


register_database_adapter(
    "bm25",
    lambda connection, dataset: BM25Adapter(connection, dataset),
)
