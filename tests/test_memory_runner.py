import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canonical_memory.data import dump, generate
from canonical_memory.llm import model_settings
from canonical_memory.memory import Evidence, MemoryHit, create_memory, resolve_hits
from canonical_memory.runner import execute, load_experiment, verify_state


class BrokenWriteMemory:
    def initialize(self, facts, entities):
        pass

    def apply_changes(self, operations):
        raise OSError("event write failed")

    def search(self, text, limit):
        return []

    def describe(self):
        return {"adapter": "fixture"}

    def close(self):
        pass


class MemoryRunnerTests(unittest.TestCase):
    def test_graph_join_and_tree_read_the_current_index(self):
        dataset = generate("smoke", 2, query_groups=2)
        queries = {query["id"]: query["text"] for query in dataset["queries"]}
        group = "smoke_g0000"
        for adapter in ("graph", "structured", "hierarchical"):
            with self.subTest(adapter=adapter):
                memory = create_memory({"adapter": adapter}, {}, adapter)
                try:
                    memory.initialize(dataset["facts"], dataset["entities"])
                    hits = memory.search(queries[f"{group}_s0_multi_hop"], 20)
                    ids = [identifier for hit in hits for identifier in hit.evidence_ids]
                    expected = [f"{group}_owned_by@v1", f"{group}_led_by@v1"]
                    self.assertTrue(set(expected) <= set(ids))
                    if adapter == "hierarchical":
                        self.assertTrue(all(identifier.startswith(group) for identifier in ids))
                        self.assertEqual(memory.search_status, "branch")
                        self.assertGreater(len(memory.search("Сервис", 20)), len(hits))
                        self.assertEqual(memory.search_status, "all_leaves")
                    else:
                        self.assertEqual(ids, expected)
                        self.assertEqual(memory.search(f"Расскажи о {group}", 20), [])
                        self.assertEqual(memory.search_status, "entity_not_recognized")
                    for event in dataset["events"][:3]:
                        memory.apply_changes(event["operations"])
                    active = {
                        item["id"]: Evidence.from_fact(item)
                        for item in dataset["facts"] if item["predicate"] != "region"
                    }
                    for event in dataset["events"][:2]:
                        for operation in event["operations"]:
                            active[operation["fact_id"]] = Evidence.from_fact(operation["fact"])
                    verify_state(memory, active)
                    ids = [identifier
                           for hit in memory.search(queries[f"{group}_s2_current_database"], 20)
                           for identifier in hit.evidence_ids]
                    self.assertIn(f"{group}_uses_database@v2", ids)
                    self.assertNotIn(f"{group}_uses_database@v1", ids)
                    if adapter != "hierarchical":
                        self.assertEqual(memory.search(queries[f"{group}_s3_current_region"], 20), [])
                finally:
                    memory.close()

    def test_resolves_ranked_versions_and_keeps_only_active_context(self):
        old = Evidence("fact@v1", "fact", 1, "old")
        current = Evidence("fact@v2", "fact", 2, "current")
        removed = Evidence("gone@v1", "gone", 1, "removed")
        active = {"fact": current}
        known = {item.id: item for item in (old, current, removed)}
        hits = [MemoryHit((old.id, current.id), 1.0), MemoryHit((current.id, removed.id), 1.0)]
        result = resolve_hits(hits, active, known, 3)
        self.assertEqual(result.ids, [old.id, current.id, removed.id])
        self.assertEqual(result.context, [{"id": current.id, "text": current.text}])
        self.assertEqual(result.stale_versions, [old.id])
        self.assertEqual(result.deleted_facts, [removed.id])
        self.assertEqual(result.tied_hits, 1)
        with self.assertRaisesRegex(ValueError, "Unknown evidence ID"):
            resolve_hits([MemoryHit(("fact@v3",))], active, known, 3)

    def test_model_profile_requires_its_own_digest(self):
        protocol = {"llm": {"model": "base", "expected_digest": "digest-a", "seed": 42}}
        profile = {"model": "new"}
        config = {"llm_model": "candidate", "models": {"candidate": profile}}
        with self.assertRaisesRegex(ValueError, "must pin"):
            model_settings(protocol, config)
        profile["expected_digest"] = "digest-b"
        self.assertEqual(model_settings(protocol, config),
                         {"model": "new", "expected_digest": "digest-b", "seed": 42})

    def test_write_failure_keeps_other_method_and_persists_errors(self):
        protocol = json.loads((ROOT / "configs" / "protocol_v1.json").read_text(encoding="utf-8"))

        def read_rows(directory, name):
            return [json.loads(line) for line in (directory / name).read_text(encoding="utf-8").splitlines()]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.json"
            dump(dataset, generate("smoke", 2, query_groups=2))
            config = {
                "dataset_path": str(dataset), "output_dir": str(root / "results"),
                "methods": {"bm25": {"adapter": "bm25"}, "faulty": {"adapter": "fixture"}},
            }
            from canonical_memory.memory import _MEMORY_FACTORIES

            with (
                patch.dict(_MEMORY_FACTORIES, fixture=lambda *args: BrokenWriteMemory()),
                patch("canonical_memory.runner.inventory", return_value={}),
                redirect_stdout(StringIO()),
            ):
                outcome = execute(config, protocol)
            rows = read_rows(outcome.path, "per_query.jsonl")
            errors = read_rows(outcome.path, "errors.jsonl")
            operations = read_rows(outcome.path, "operations.jsonl")
            summary = json.loads((outcome.path / "summary.json").read_text(encoding="utf-8"))
            replay_config, replay_protocol = load_experiment(outcome.path / "config.json")

        self.assertEqual(len(rows), 16)
        self.assertEqual((replay_config, replay_protocol), (config, protocol))
        self.assertEqual(outcome.errors, len(errors))
        self.assertEqual(summary["status"], "complete_with_errors")
        self.assertTrue(all(row["status"] == "ok" for row in rows if row["method"] == "bm25"))
        self.assertTrue(all(row["status"] == "error" for row in rows if row["method"] == "faulty" and row["step"] > 0))
        self.assertTrue(any(row["mrr"] == 0.0 for row in rows if row["method"] == "faulty" and row["status"] == "error"))
        self.assertEqual(sum(row["operation"] == "apply_event" and row["method"] == "faulty" for row in operations), 1)
        self.assertTrue(any(row["error_stage"] == "apply_event" for row in errors))
