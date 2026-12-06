import argparse
from pathlib import Path

from database import DatabaseRecord, create_database_adapter, default_database_url
from retrieval_datasets.criminal_code import DEFAULT_PDF, build_records, point_id
from retrieval_datasets.pdf_folder import build_folder_records, folder_collection_name


COLLECTION_NAME = "criminal_code_articles"
MODEL_NAME = "intfloat/multilingual-e5-base"
VECTOR_SIZE = 768
DATASET_KEY = "russian_criminal_code"
BATCH_SIZE = 32


def collect(
    pdf_path: Path,
    database_url: str | None = None,
    backend: str = "qdrant",
) -> int:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")

    records = [
        DatabaseRecord(id=point_id(record), payload=record)
        for record in build_records(pdf_path)
    ]
    index_records(records, COLLECTION_NAME, DATASET_KEY, database_url, backend)
    print(f"Indexed {len(records)} article and point records in '{COLLECTION_NAME}'.")
    return len(records)


def index_records(
    records: list[DatabaseRecord],
    collection_name: str,
    dataset_key: str,
    database_url: str | None,
    backend: str,
) -> None:
    database_url = database_url or default_database_url(backend)
    database = create_database_adapter(backend, database_url, collection_name)
    try:
        if not database.dataset_exists():
            database.initialize(VECTOR_SIZE if database.requires_embeddings else None)

        model = None
        if database.requires_embeddings:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(MODEL_NAME)

        for start in range(0, len(records), BATCH_SIZE):
            batch = records[start:start + BATCH_SIZE]
            if model is not None:
                vectors = model.encode(
                    [f"passage: {record.payload['text']}" for record in batch],
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            else:
                vectors = [None] * len(batch)
            database.upsert([
                DatabaseRecord(
                    id=record.id,
                    payload={**record.payload, "dataset_key": dataset_key},
                    vector=vector.tolist() if vector is not None else None,
                )
                for record, vector in zip(batch, vectors, strict=True)
            ])

        database.delete_stale(dataset_key, {record.id for record in records})
    finally:
        database.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Index Criminal Code articles or a folder of PDFs.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Path to a Criminal Code PDF.")
    source.add_argument("--pdf-dir", type=Path, help="Folder of PDFs to index, including subfolders.")
    parser.add_argument("--backend", default="qdrant", help="Database adapter to use.")
    parser.add_argument(
        "--db-url",
        "--qdrant-url",
        dest="db_url",
        help="Database connection (Qdrant URL or SQLite file path; defaults by backend).",
    )
    args = parser.parse_args()

    if args.pdf_dir is None:
        indexed_count = collect(args.pdf, args.db_url, args.backend)
    else:
        try:
            records, skipped = build_folder_records(args.pdf_dir)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        for path in skipped:
            print(f"Пропущен PDF без текстового слоя: {path}")
        index_records(
            records, folder_collection_name(args.pdf_dir), "pdf_folder", args.db_url, args.backend,
        )
        indexed_count = len(records)
    print(f"Done: {indexed_count} records indexed.")


if __name__ == "__main__":
    main()
