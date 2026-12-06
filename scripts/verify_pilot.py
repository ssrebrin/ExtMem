"""Check integrity of the last real pilot; model mistakes are not transport errors."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from canonical_memory.data import digest, dump
from canonical_memory.inventory import request_json
from project_paths import RESULTS_DIR, VERIFICATION_DIR, resolve_recorded_path


def main() -> None:
    latest = json.loads((RESULTS_DIR / "protocol_pilot" / "latest.json").read_text(encoding="utf-8"))
    directory = resolve_recorded_path(latest["path"])
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    dataset = json.loads(resolve_recorded_path(manifest["dataset_path"]).read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (directory / "per_query.jsonl").read_text(encoding="utf-8").splitlines()]
    assert manifest["status"] == "complete", "Run is incomplete or has errors"
    assert manifest["dataset_sha256"] == digest(dataset), "Dataset changed"
    assert manifest["config_sha256"] == digest(config), "Config changed"
    assert manifest["vector_engine"] == "qdrant", "Expected a real Qdrant pilot"
    assert len(rows) == 48 and all(row["status"] == "ok" for row in rows), "Missing/failed records"
    retrieval = [row for row in rows if row["phase"] == "retrieval"]
    generation = [row for row in rows if row["phase"] == "generation"]
    assert len(retrieval) == 16 and len(generation) == 32
    assert all(row["stale_rate"] == 0 for row in retrieval), "Stale evidence returned"
    assert all(0 < row["prompt_tokens"] <= row["budget"] for row in generation), "Input budget violated"
    assert all(row["prompt_tokens"] == row["input_tokens_probe"] for row in generation), "Probe count mismatch"
    assert {row["step"] for row in retrieval} == set(range(6)), "Missing dynamic states"
    assert (directory / "backend_config.json").exists(), "Missing Qdrant configuration"
    collections = request_json("http://127.0.0.1:6333/collections")["result"]["collections"]
    report = {"status": "passed", "run": str(directory), "retrieval_rows": 16, "generation_rows": 32,
              "errors": 0, "input_token_range": [min(r["prompt_tokens"] for r in generation), max(r["prompt_tokens"] for r in generation)],
              "all_budgets_met": True, "probe_counts_match": True, "no_stale_evidence": True,
              "active_pilot_collections": [c["name"] for c in collections if c["name"].startswith("stage3_pilot_")],
              "all_six_states_checked": True}
    dump(VERIFICATION_DIR / "pilot_validation.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
