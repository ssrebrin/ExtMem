from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import dump, export, generate, validate
from project_paths import CONTROLLED_DIR, CONFIGS_DIR, RESULTS_DIR, VERIFICATION_DIR, display_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled data and protocol pilot")
    commands = parser.add_subparsers(dest="command", required=True)
    generate_parser = commands.add_parser("generate")
    generate_parser.add_argument("--output", type=Path, default=CONTROLLED_DIR)
    validate_parser = commands.add_parser("validate")
    validate_parser.add_argument("dataset", type=Path)
    commands.add_parser("inventory").add_argument("--output", type=Path, default=VERIFICATION_DIR / "environment.json")
    pilot = commands.add_parser("pilot")
    pilot.add_argument("--dataset", type=Path, default=CONTROLLED_DIR / "smoke" / "dataset.json")
    pilot.add_argument("--config", type=Path, default=CONFIGS_DIR / "protocol_v1.json")
    pilot.add_argument("--output", type=Path, default=RESULTS_DIR / "protocol_pilot")
    pilot.add_argument("--with-llm", action="store_true")
    pilot.add_argument("--embedding", choices=("e5", "nomic"), default="e5")
    pilot.add_argument("--vector-engine", choices=("qdrant", "exact_cosine_numpy"), default="qdrant")
    experiment = commands.add_parser("experiment", help="Run an experiment from a JSON configuration")
    experiment.add_argument("--config", type=Path, default=CONFIGS_DIR / "experiment_dev.json")
    experiment.add_argument("--retrieval-only", action="store_true", help="Skip generation for this run")
    report = commands.add_parser("report", help="Export tables and charts from saved experiment runs")
    report.add_argument("runs", type=Path, nargs="+")
    report.add_argument("--output", type=Path, required=True, help="New directory for the report")
    args = parser.parse_args()
    if args.command == "generate":
        manifest = []
        for split, size, selected in (("smoke", 2, 2), ("dev", 20, 20), ("test", 50, 50), ("test", 500, 50), ("test", 2000, 50)):
            name = split if split != "test" else f"test_{size:04d}"
            dataset = generate(split, size, query_groups=selected)
            report = export(dataset, args.output / name)
            manifest.append({"path": display_path(args.output / name / "dataset.json"), **report})
            print(f"{name}: {report['initial_facts']} facts, {report['queries']} queries")
        dump(args.output / "manifest.json", {"format_version": "1.0.0", "datasets": manifest})
    elif args.command == "validate":
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        import jsonschema
        schema = json.loads((Path(__file__).parent / "dataset.schema.json").read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(schema).validate(dataset)
        print(json.dumps(validate(dataset), ensure_ascii=False, indent=2))
    elif args.command == "inventory":
        from .inventory import inventory
        dump(args.output, inventory())
        print(args.output)
    elif args.command == "pilot":
        from .pilot import run
        print(run(args))
    elif args.command == "experiment":
        from .runner import execute, load_experiment

        try:
            config, protocol = load_experiment(args.config)
        except (OSError, ValueError) as error:
            commands.choices["experiment"].error(str(error))
        if args.retrieval_only:
            config["llm_model"] = None
        result = execute(config, protocol)
        print(result.path)
        if result.errors:
            raise SystemExit(1)
    elif args.command == "report":
        from .report import create_report

        try:
            print(create_report(args.runs, args.output))
        except (OSError, ValueError, KeyError) as error:
            commands.choices["report"].error(str(error))


if __name__ == "__main__":
    main()
