"""Validate all published datasets, split isolation, nesting, schema and exports."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jsonschema

from canonical_memory.data import digest, dump, representation_evidence, snapshot, validate, evidence_id
from project_paths import CONTROLLED_DIR, CANONICAL_SCHEMA, VERIFICATION_DIR, resolve_recorded_path


def main() -> None:
    root = CONTROLLED_DIR
    schema = json.loads(CANONICAL_SCHEMA.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    reports = []
    data_by_name = {}
    for row in manifest["datasets"]:
        path = resolve_recorded_path(row["path"])
        dataset = json.loads(path.read_text(encoding="utf-8"))
        validator.validate(dataset)
        report = validate(dataset)
        assert report["content_sha256"] == row["content_sha256"], "Dataset hash mismatch"
        expected = {evidence_id(f): f["text"] for f in snapshot(dataset, 0).values()}
        for method in ("lexical", "vector", "graph", "hierarchical", "structured"):
            payload = json.loads((path.parent / "representations" / f"{method}.json").read_text(encoding="utf-8"))
            assert representation_evidence(payload, method) == expected, "Export mismatch"
        public = [json.loads(line) for line in (path.parent / "queries.public.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(public) == len(dataset["queries"])
        assert all(set(q) == {"id", "group_id", "at_step", "text"} for q in public), "Gold leaked into public file"
        data_by_name[path.parent.name] = dataset
        reports.append(report)
        print(f"{path.parent.name}: schema, gold, snapshots and exports OK")
    smallest = data_by_name["test_0050"]
    for name in ("test_0500", "test_2000"):
        larger = data_by_name[name]
        assert smallest["facts"] == larger["facts"][:len(smallest["facts"])], "Corpora not nested"
        assert smallest["queries"] == larger["queries"], "Scaling changed the query set"
        assert smallest["events"] == larger["events"], "Scaling changed the events"
    name_sets = []
    for name in ("smoke", "dev", "test_0050"):
        name_sets.append({e["name"] for e in data_by_name[name]["entities"] if e["type"] in {"service", "team", "person"}})
    assert not any(a & b for i, a in enumerate(name_sets) for b in name_sets[i + 1:]), "Split leakage"
    dump(VERIFICATION_DIR / "stage3_validation.json", {"status": "passed", "datasets": reports,
        "schema_validated": True, "public_queries_have_no_gold": True, "dev_test_entity_names_disjoint": True,
        "test_corpora_nested": True, "scaling_queries_and_events_identical": True})


if __name__ == "__main__":
    main()
