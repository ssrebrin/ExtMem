"""Extract searchable PDF fragments with their file and page references."""

import hashlib
import json
import uuid
from pathlib import Path

from database import DatabaseRecord
from .text import split_long_text


def folder_collection_name(folder: Path) -> str:
    digest = hashlib.sha256(folder.resolve().as_posix().encode("utf-8")).hexdigest()
    return f"pdf_folder_{digest[:32]}"


def build_folder_records(folder: Path) -> tuple[list[DatabaseRecord], list[str]]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    if not folder.is_dir():
        raise FileNotFoundError(f"Папка не найдена: {folder}")
    pdfs = sorted(
        path for path in folder.rglob("*")
        if path.suffix.lower() == ".pdf" and path.is_file()
    )
    if not pdfs:
        raise ValueError(f"В папке нет PDF: {folder}")

    records = []
    skipped = []
    for path in pdfs:
        source = path.relative_to(folder).as_posix()
        initial_count = len(records)
        try:
            with path.open("rb") as stream:
                for page_number, page in enumerate(PdfReader(stream).pages, start=1):
                    text = " ".join((page.extract_text() or "").split())
                    for chunk_index, chunk in enumerate(split_long_text(text)):
                        key = json.dumps([source, page_number, chunk_index])
                        records.append(DatabaseRecord(
                            id=str(uuid.uuid5(uuid.NAMESPACE_URL, key)),
                            payload={"source": source, "page": page_number, "text": chunk},
                        ))
        except (OSError, PdfReadError) as error:
            raise ValueError(f"Не удалось прочитать PDF {path}: {error}") from error
        if len(records) == initial_count:
            skipped.append(source)
    if not records:
        raise ValueError(f"Ни в одном PDF в папке {folder} не найден текстовый слой.")
    return records, skipped
