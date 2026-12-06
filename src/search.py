from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from database import create_database_adapter, default_database_url, group_search_hits
from collect import COLLECTION_NAME, MODEL_NAME
from retrieval_datasets.pdf_folder import folder_collection_name

if TYPE_CHECKING:
    from database import DatabaseAdapter, SearchHit
    from sentence_transformers import SentenceTransformer


@dataclass
class ArticleMatch:
    article_number: str
    score: float
    title: str
    record_type: str
    part_number: str | None


def search_hits(
    query: str,
    model: SentenceTransformer | None,
    database: DatabaseAdapter,
    limit: int,
) -> list[SearchHit]:
    if not query.strip():
        raise ValueError("Search query must not be empty.")
    if limit < 1:
        raise ValueError("Result limit must be at least 1.")

    vector = None
    if database.requires_embeddings:
        if model is None:
            raise ValueError("This database adapter requires an embedding model.")
        vector = model.encode(
            f"query: {query.strip()}",
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()
    return database.search(query=query.strip(), vector=vector, limit=limit)


def find_articles(
    query: str,
    model: SentenceTransformer | None,
    database: DatabaseAdapter,
    limit: int = 5,
) -> list[ArticleMatch]:
    if limit < 1:
        raise ValueError("Result limit must be at least 1.")
    hits = search_hits(query, model, database, limit * 20)
    return [
        ArticleMatch(
            article_number=str(hit.payload["article_number"]),
            score=hit.score,
            title=str(hit.payload.get("title", "")),
            record_type=str(hit.payload.get("record_type", "")),
            part_number=hit.payload.get("part_number"),
        )
        for hit in group_search_hits(hits, "article_number", limit)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Criminal Code articles or PDF fragments.")
    parser.add_argument("query", nargs="?", help="Search phrase, for example: банкротство")
    parser.add_argument("--limit", type=int, default=5, help="Maximum number of results to return.")
    parser.add_argument("--pdf-dir", type=Path, help="Folder of PDFs previously indexed with collect.")
    parser.add_argument("--backend", default="qdrant", help="Database adapter to use.")
    parser.add_argument(
        "--db-url",
        "--qdrant-url",
        dest="db_url",
        help="Database connection (Qdrant URL or SQLite file path; defaults by backend).",
    )
    args = parser.parse_args()
    query = args.query or input("Введите запрос: ")

    database_url = args.db_url or default_database_url(args.backend)
    collection_name = COLLECTION_NAME if args.pdf_dir is None else folder_collection_name(args.pdf_dir)
    database = create_database_adapter(args.backend, database_url, collection_name)
    try:
        if not database.dataset_exists():
            collect_command = f"python run.py collect --backend {args.backend}"
            if args.pdf_dir is not None:
                collect_command += f' --pdf-dir "{args.pdf_dir}"'
            if args.db_url is not None:
                collect_command += f' --db-url "{args.db_url}"'
            parser.error(f"Индекс не найден. Сначала выполните {collect_command}")

        model = None
        if database.requires_embeddings:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(MODEL_NAME)
        if args.pdf_dir is not None:
            hits = search_hits(query, model, database, args.limit)
            if not hits:
                print("Подходящие фрагменты не найдены.")
            for hit in hits:
                print(f"{hit.payload['source']}, стр. {hit.payload['page']} (score: {hit.score:.3f})")
                print(hit.payload["text"])
            return

        matches = find_articles(query, model, database, args.limit)
        if not matches:
            print("Подходящие статьи не найдены.")
            return

        for match in matches:
            details = f" — {match.title}" if match.title else ""
            if match.part_number is not None:
                details += f", пункт {match.part_number}"
            print(f"Статья {match.article_number} (score: {match.score:.3f}){details}")
    finally:
        database.close()


if __name__ == "__main__":
    main()
