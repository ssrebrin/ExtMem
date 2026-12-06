from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchmark import DEFAULT_CONFIG, load_config
from collect import DEFAULT_PDF
from database import BM25_DATABASE_PATH
from evaluate import QUERIES_PATH
from experiment import FACTS_PATH
from project_paths import CANONICAL_SCHEMA, CONTROLLED_DIR, resolve_recorded_path


class ProjectLayoutTests(unittest.TestCase):
    def test_versioned_inputs_survive_relocation(self):
        for path in (FACTS_PATH, CANONICAL_SCHEMA):
            with self.subTest(path=path):
                self.assertTrue(path.is_file(), str(path))
                self.assertTrue(path.is_relative_to(ROOT))

    def test_local_criminal_code_paths(self):
        self.assertEqual(DEFAULT_PDF.parent, ROOT / "data" / "criminal_code")
        self.assertEqual(QUERIES_PATH.parent, DEFAULT_PDF.parent)
        self.assertEqual(BM25_DATABASE_PATH, ROOT / "data" / "indexes" / "uk_bm25.sqlite3")

    def test_membench_config_resolves_relative_to_config_directory(self):
        config = load_config(DEFAULT_CONFIG)
        self.assertEqual(
            config["dataset_path"],
            ROOT / "data" / "membench" / "Categorical data" / "FirstAgent" / "Single-hop.json",
        )
        self.assertEqual(config["results_dir"], ROOT / "results" / "membench")

    def test_old_controlled_manifest_paths_still_resolve(self):
        old = ROOT / "Data" / "controlled" / "v1" / "smoke" / "dataset.json"
        self.assertTrue(resolve_recorded_path(old).is_file())
        self.assertEqual(json.loads(resolve_recorded_path(old).read_text(encoding="utf-8"))["metadata"]["split"], "smoke")

    def test_launcher_works_from_another_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            command = subprocess.run([sys.executable, str(ROOT / "run.py"), "data", "validate", str(CONTROLLED_DIR / "smoke" / "dataset.json")],
                                     cwd=directory, capture_output=True, text=True, encoding="utf-8", timeout=15)
        self.assertEqual(command.returncode, 0, command.stderr)
        self.assertTrue(json.loads(command.stdout)["five_representations_lossless"])


if __name__ == "__main__":
    unittest.main()
