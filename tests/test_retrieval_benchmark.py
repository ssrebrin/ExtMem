import csv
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

from retrieval_benchmark import load_config, run_benchmark
from retrieval_datasets import DATASET_LOADERS
from retrieval_datasets.contracts import Document, Query, RetrievalDataset


class RetrievalBenchmarkTests(unittest.TestCase):
    def run_fixture(self, dataset):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.json"
            path.write_text(json.dumps({
                "dataset": "fixture",
                "dataset_path": "input.json",
                "backend": "bm25",
                "results_dir": "results",
                "k_values": [1, 3],
            }), encoding="utf-8")
            with patch.dict(DATASET_LOADERS, {"fixture": lambda config: dataset}), redirect_stdout(StringIO()):
                run = run_benchmark(load_config(path))
            with (run / "01_fixture" / "bm25" / "per_query.csv").open(
                encoding="utf-8-sig", newline="",
            ) as file:
                rows = list(csv.DictReader(file))
            with (run / "summary.csv").open(encoding="utf-8-sig", newline="") as file:
                summary, = csv.DictReader(file)
            return rows, summary

    def test_search_applies_query_scope_before_ranking(self):
        dataset = RetrievalDataset(
            documents=[
                Document("turn-1", "apple", scope_id="scope-1"),
                Document("turn-2", "apple apple", scope_id="scope-2"),
            ],
            queries=[
                Query("q1", "apple", "test", scope_id="scope-1"),
                Query("q2", "apple", "test", scope_id="scope-2"),
            ],
            relevance={"q1": ("turn-1",), "q2": ("turn-2",)},
        )
        rows, summary = self.run_fixture(dataset)
        self.assertEqual([row["retrieved_doc_ids"] for row in rows], ["turn-1", "turn-2"])
        self.assertEqual(float(summary["recall_at_1"]), 1.0)

    def test_groups_fragments_and_excludes_queries_without_references(self):
        dataset = RetrievalDataset(
            documents=[
                Document("chunk-1", "apple", metadata={"article": 1}),
                Document("chunk-2", "apple", metadata={"article": 1}),
                Document("chunk-3", "apple", metadata={"article": 2}),
            ],
            queries=[Query("q1", "apple", "test"), Query("q2", "orange", "test")],
            relevance={"q1": ("1", "2"), "q2": ()},
            result_group_field="article",
            candidate_multiplier=20,
        )
        rows, summary = self.run_fixture(dataset)
        self.assertCountEqual(rows[0]["retrieved_doc_ids"].split("|"), ["1", "2"])
        self.assertEqual(rows[1]["mrr"], "")
        self.assertEqual(summary["queries_total"], "2")
        self.assertEqual(summary["queries_scored"], "1")
        self.assertEqual(float(summary["recall_at_3"]), 1.0)
