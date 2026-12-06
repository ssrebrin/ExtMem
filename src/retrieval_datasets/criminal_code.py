"""Prepare documents and relevance labels for the Criminal Code corpus."""
import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any

from project_paths import CRIMINAL_CODE_DIR
from .contracts import Document, Query, RetrievalDataset
from .text import split_long_text


DEFAULT_PDF = CRIMINAL_CODE_DIR / "Ugolovnyy_kodex_Rossiyskoy_Federatsii.pdf"
QUERIES_PATH = CRIMINAL_CODE_DIR / "queries.json"

ARTICLE_PATTERN = re.compile(
    r"(?m)^[ \t]*Статья[ \t]+(\d+(?:[._]\d+)?)[ \t]*\.[ \t]*(.*)$"
)
PART_PATTERN = re.compile(r"(?m)^[ \t]*(\d{1,3})\.[ \t]*(?:\r?\n[ \t]*)?")


def normalize_text(text: str) -> str:
    text = re.sub(
        r"(?<=[А-Яа-яЁёA-Za-z])-\s+(?=[а-яёa-z])",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"Комментарий к статье\s+\d+(?:\.\d+)?", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_records(pdf_path: Path) -> list[dict[str, Any]]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    raw_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    headings = list(ARTICLE_PATTERN.finditer(raw_text))
    if not headings:
        raise ValueError(f"No article headings found in PDF: {pdf_path}")

    records = []
    for index, heading in enumerate(headings):
        article_number = heading.group(1).replace("_", ".")
        title = normalize_text(heading.group(2))
        body_end = headings[index + 1].start() if index + 1 < len(headings) else len(raw_text)
        body = raw_text[heading.end():body_end]

        article_text = f"Статья {article_number}. {title}".strip()
        records.append({
            "article_number": article_number,
            "title": title,
            "record_type": "article",
            "part_number": None,
            "text": article_text,
        })

        parts = list(PART_PATTERN.finditer(body))
        sections = []
        if parts:
            preamble = normalize_text(body[:parts[0].start()])
            if preamble:
                sections.append((None, preamble, "article"))
            for part_index, part in enumerate(parts):
                section_end = parts[part_index + 1].start() if part_index + 1 < len(parts) else len(body)
                section = normalize_text(body[part.end():section_end])
                if section:
                    sections.append((part.group(1), section, "point"))
        else:
            content = normalize_text(body)
            if content:
                sections.append((None, content, "article"))

        for part_number, section, record_type in sections:
            prefix = f"Статья {article_number}. {title}. "
            if part_number is not None:
                prefix += f"Пункт {part_number}. "
            for chunk_index, chunk in enumerate(split_long_text(prefix + section)):
                records.append({
                    "article_number": article_number,
                    "title": title,
                    "record_type": record_type,
                    "part_number": part_number,
                    "chunk_index": chunk_index,
                    "text": chunk,
                })

    for record_index, record in enumerate(records):
        record["record_index"] = record_index
    return records


def point_id(record: dict[str, Any]) -> str:
    stable_key = "|".join((
        record["article_number"],
        record["record_type"],
        str(record["part_number"]),
        str(record.get("chunk_index", 0)),
        str(record["record_index"]),
        hashlib.sha256(record["text"].encode("utf-8")).hexdigest(),
    ))
    return str(uuid.uuid5(uuid.NAMESPACE_URL, stable_key))


def load_queries(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        queries = json.load(file)

    if not isinstance(queries, list) or not queries:
        raise ValueError(f"Expected a non-empty JSON list of queries in {path}")

    seen_ids = set()
    for query in queries:
        if not isinstance(query, dict):
            raise ValueError("Each query entry must be a JSON object.")
        if not all(key in query for key in ("id", "query", "expected_articles", "type")):
            raise ValueError(f"Query entry is missing a required field: {query}")
        if not isinstance(query["expected_articles"], list):
            raise ValueError(f"expected_articles must be a list for query {query['id']}")
        if query["id"] in seen_ids:
            raise ValueError(f"Duplicate query id: {query['id']}")
        seen_ids.add(query["id"])

    return queries


def load(config: dict[str, Any]) -> RetrievalDataset:
    pdf_path = config["dataset_path"]
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")

    documents = [
        Document(
            id=point_id(record),
            text=record["text"],
            metadata={key: value for key, value in record.items() if key != "text"},
        )
        for record in build_records(pdf_path)
    ]
    items = load_queries(config.get("queries_path", QUERIES_PATH))
    queries = [
        Query(id=str(item["id"]), text=item["query"], group=item["type"])
        for item in items
    ]
    relevance = {
        str(item["id"]): tuple(str(number) for number in item["expected_articles"])
        for item in items
    }
    return RetrievalDataset(
        documents,
        queries,
        relevance,
        result_group_field="article_number",
        candidate_multiplier=20,
    )
