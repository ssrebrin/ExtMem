"""Compatibility entry point for the eight-query protocol pilot."""
from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

from .runner import execute


def run(args: Namespace) -> Path:
    config = {
        "dataset_path": str(args.dataset.resolve()),
        "output_dir": str(args.output.resolve()),
        "query_selection": "diagnostic",
        "pilot_only": True,
        "methods": {
            "bm25": {"adapter": "bm25"},
            "vector": {"adapter": args.vector_engine, "embedding": args.embedding},
        },
        "llm_model": "protocol" if args.with_llm else None,
    }
    protocol = json.loads(args.config.read_text(encoding="utf-8"))
    result = execute(config, protocol)
    if result.errors:
        raise SystemExit(f"Pilot completed with errors. See {result.path / 'errors.jsonl'}")
    return result.path
