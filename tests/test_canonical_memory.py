from __future__ import annotations

import copy
import json
import tempfile
import unittest
import sys
from pathlib import Path

import jsonschema

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project_paths import CANONICAL_SCHEMA

from canonical_memory.data import ABSTENTION, digest, evidence_id, export, generate, snapshot, validate
from canonical_memory.metrics import answer_metrics, cluster_interval, paired_interval, retrieval_metrics
from canonical_memory.context import pack_context


class CanonicalDataTests(unittest.TestCase):
    def setUp(self):
        self.data = generate("smoke", 2, query_groups=2)

    def test_schema_and_all_representations_at_each_state(self):
        schema = json.loads(CANONICAL_SCHEMA.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(schema).validate(self.data)
        report = validate(self.data)
        self.assertTrue(report["five_representations_lossless"])
        self.assertEqual([row["active_facts"] for row in report["snapshot_hashes"].values()], [12, 14, 14, 12, 12, 10])

    def test_add_update_and_delete_ground_truth(self):
        group = "smoke_g0000"
        questions = {q["id"]: q for q in self.data["queries"]}
        self.assertEqual(questions[f"{group}_s1_current_cache"]["answers"], ["Redis"])
        self.assertEqual(questions[f"{group}_s5_current_cache"]["answers"], [ABSTENTION])
        self.assertEqual(questions[f"{group}_s3_current_region"]["evidence_sets"], [])
        initial = snapshot(self.data, 0)[f"{group}_uses_database"]
        updated = snapshot(self.data, 2)[f"{group}_uses_database"]
        final = snapshot(self.data, 4)[f"{group}_uses_database"]
        self.assertEqual([initial["version"], updated["version"], final["version"]], [1, 2, 3])
        self.assertEqual(len({f["object"]["value"] for f in (initial, updated, final)}), 3)

    def test_two_hop_gold_requires_both_relations(self):
        q = next(q for q in self.data["queries"] if q["type"] == "multi_hop")
        self.assertEqual(len(q["evidence_sets"][0]), 2)
        self.assertEqual(q["answers"], [next(e["name"] for e in self.data["entities"] if e["id"] == "smoke_g0000_person")])

    def test_export_never_includes_gold_in_public_queries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            export(self.data, path)
            public = [json.loads(line) for line in (path / "queries.public.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertTrue(all(set(row) == {"id", "text", "group_id", "at_step"} for row in public))
            legacy = json.loads((path / "legacy/queries.json").read_text(encoding="utf-8"))
            self.assertEqual(len(legacy), 12)

    def test_reproducible_and_nested_corpora(self):
        self.assertEqual(digest(self.data), digest(generate("smoke", 2, query_groups=2)))
        larger = generate("smoke", 5, query_groups=2)
        self.assertEqual(self.data["facts"], larger["facts"][:12])
        self.assertEqual(self.data["queries"], larger["queries"])

    def test_dev_and_test_do_not_share_service_names(self):
        dev = generate("dev", 2, query_groups=2)
        test = generate("test", 2, query_groups=2)
        dev_names = {e["name"] for e in dev["entities"] if e["type"] in {"service", "team", "person"}}
        test_names = {e["name"] for e in test["entities"] if e["type"] in {"service", "team", "person"}}
        self.assertFalse(dev_names & test_names)

    def test_rejects_incorrect_gold(self):
        self.data["queries"][0]["answers"] = ["wrong"]
        with self.assertRaisesRegex(ValueError, "ground truth"):
            validate(self.data)

    def test_rejects_skipped_version(self):
        self.data["events"][1]["operations"][0]["fact"]["version"] = 7
        with self.assertRaisesRegex(ValueError, "version"):
            validate(self.data)

    def test_rejects_text_that_disagrees_with_fact(self):
        self.data["facts"][0]["text"] = "A different statement."
        with self.assertRaisesRegex(ValueError, "disagree"):
            validate(self.data)

    def test_rejects_duplicate_active_values(self):
        other = copy.deepcopy(self.data["facts"][0])
        other["id"] = "duplicate_slot"
        self.data["facts"].append(other)
        with self.assertRaisesRegex(ValueError, "functional"):
            validate(self.data)


class MetricTests(unittest.TestCase):
    def test_rank_recall_and_duplicates(self):
        metrics = retrieval_metrics(["noise", "a", "a", "b"], [["a", "b"]])
        self.assertEqual(metrics["mrr"], 0.5)
        self.assertEqual(metrics["recall_at_1"], 0)
        self.assertEqual(metrics["recall_at_3"], 1)
        self.assertEqual(metrics["precision_at_5"], 2 / 5)

    def test_negative_has_undefined_retrieval_recall(self):
        self.assertIsNone(retrieval_metrics(["noise"], [])["mrr"])

    def test_invalid_citations_are_penalized(self):
        query = {"answers": ["PostgreSQL"], "evidence_sets": [["a"]]}
        metrics = answer_metrics("postgresql.", ["a", "invented"], ["a"], query)
        self.assertTrue(metrics["answer_correct"])
        self.assertEqual(metrics["citation_precision"], 0.5)
        self.assertFalse(metrics["supported_answer_correct"])
        self.assertEqual(metrics["invalid_citation_count"], 1)

    def test_correct_answer_without_full_support_is_not_grounded(self):
        query = {"answers": ["Иван"], "evidence_sets": [["a", "b"]]}
        metrics = answer_metrics("Иван", ["a"], ["a"], query)
        self.assertEqual(metrics["evidence_recall"], 0.5)
        self.assertFalse(metrics["supported_answer_correct"])

    def test_single_group_has_no_confidence_interval(self):
        self.assertIsNone(cluster_interval([{"group_id": "a", "score": 1}], "score"))
        rows = [{"group_id": group, "score": 1} for group in ("a", "b")]
        self.assertEqual(cluster_interval(rows, "score", iterations=100), [1, 1])

    def test_paired_interval_preserves_query_alignment(self):
        left = [{"query_id": "a", "group_id": "x", "score": 1}, {"query_id": "b", "group_id": "y", "score": 0}]
        self.assertEqual(paired_interval(left, list(reversed(left)), "score", iterations=100), [0, 0])
        with self.assertRaises(ValueError):
            paired_interval(left, left[:1], "score")

    def test_packing_keeps_whole_facts_and_counts_template(self):
        candidates = [{"id": "a", "text": "a"}, {"id": "b", "text": "b"}]
        counts = iter((120, 80))
        packed, report = pack_context("q", candidates, 100, lambda messages: next(counts))
        self.assertEqual([d["id"] for d in packed], ["a"])
        self.assertEqual(report["input_tokens_probe"], 80)
        self.assertEqual(report["token_count_calls"], 2)


if __name__ == "__main__":
    unittest.main()
