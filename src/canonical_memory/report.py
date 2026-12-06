"""Export experiment tables and compare saved runs without rerunning the models."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

from .runner import percentile


def read_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_table(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def operation_metrics(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if row.get("method") and row["operation"] in {"create_adapter", "initialize", "apply_event", "add", "update", "delete"}:
            groups.setdefault((row["method"], row["operation"]), []).append(row)
    result = []
    for (method, operation), group in sorted(groups.items()):
        durations = [row["latency_ms"] for row in group if row["status"] == "ok"]
        result.append({
            "method": method, "operation": operation, "rows": len(group), "errors": len(group) - len(durations),
            "mean_ms": mean(durations) if durations else None,
            "p50_ms": percentile(durations, 0.50), "p95_ms": percentile(durations, 0.95),
        })
    return result


def plot(rows: list[dict], output: Path, k_label: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    specs = (
        ("retrieval", k_label, k_label.replace("recall_at_", "Recall@"), True),
        ("generation", "supported_answer_correct", "Доля верных ответов с подтверждением", True),
        ("retrieval", "retrieval_latency_ms_p95", "Задержка поиска p95, мс", False),
        ("generation", "total_latency_ms_p95", "Полное время ответа p95, мс", False),
    )
    panels = []
    for phase, metric, title, rate in specs:
        data = [row for row in rows if row["phase"] == phase and row.get(metric) is not None
                and row["errors"] < row["rows"]]
        if data:
            panels.append((metric, title, rate, data))
    if not panels:
        return
    counts = [len(items) for _, _, _, items in panels]
    fig, axes = plt.subplots(len(panels), 1, squeeze=False, figsize=(10, sum(max(2, n * 0.35 + 1) for n in counts)),
                             gridspec_kw={"height_ratios": [max(3, count) for count in counts]}, layout="constrained")
    for axis, (metric, title, rate, data) in zip(axes[:, 0], panels):
        labels = [f"{row['method']} · {row['run']}" + (f" ({row['errors']} ош.)" if row["errors"] else "")
                  for row in data]
        colors = ["#9a5525" if row["errors"] else "#326c8e" for row in data]
        axis.barh(labels, [row[metric] for row in data], color=colors)
        axis.invert_yaxis()
        axis.set_title(title, loc="left")
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
        if rate:
            axis.set_xlim(0, 1)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def create_report(runs: list[Path], output: Path) -> Path:
    rows, comparable, operations, resources, run_info = [], [], [], [], []
    for index, run in enumerate(runs, 1):
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        label = f"{index}. {run.name}"
        experiment, protocol = config["experiment"], config["protocol"]
        run_info.append({
            "run": label, "status": manifest["status"], "errors": summary["errors"],
            "dataset_sha256": manifest.get("dataset_sha256"), "config_sha256": manifest.get("config_sha256"),
            "model_config_sha256": manifest.get("model_config_sha256"),
            "query_selection": experiment.get("query_selection", "diagnostic"),
            "budget": experiment.get("context_budget", protocol["context"]["pilot_budget"]),
            "model": summary.get("model"), "vector_engine": summary.get("vector_engine"),
            "e5_revision": summary.get("e5_revision"),
        })
        for scope, value, results in (
            ("all", "", summary["results"]),
            *(("type", name, group) for name, group in summary.get("by_type", {}).items()),
            *(("step", step, group) for step, group in summary.get("by_step", {}).items()),
        ):
            for label_key, metrics in results.items():
                phase, method = label_key.split(":", 1)
                row = {"run": label, "scope": scope, "value": value, "phase": phase, "method": method, **metrics}
                rows.append(row)
                if scope == "all":
                    comparable.append(row)
        operations.extend({"run": label, **row} for row in operation_metrics(read_lines(run / "operations.jsonl")))
        for row in read_lines(run / "resources.jsonl"):
            unavailable = json.dumps(row["unavailable"], ensure_ascii=False)
            resources.append({"run": label, **row, "unavailable": unavailable})

    output.mkdir(parents=True, exist_ok=False)
    base = ["run", "scope", "value", "phase", "method", "rows", "errors"]
    fields = base + sorted({key for row in rows for key in row} - set(base))
    write_table(output / "metrics.csv", fields, rows)
    write_table(output / "comparison.csv", fields, comparable)
    write_table(output / "runs.csv", list(run_info[0]), run_info)
    write_table(output / "operations.csv", ["run", "method", "operation", "rows", "errors", "mean_ms", "p50_ms", "p95_ms"], operations)
    write_table(output / "resources.csv", ["run", "method", "step", "point", "python_rss_bytes", "backend_rss_bytes",
                "llm_rss_bytes", "index_bytes", "disk_bytes", "unavailable"], resources)
    recall_fields = sorted((field for field in fields if field.startswith("recall_at_")),
                           key=lambda field: int(field.rsplit("_", 1)[1]))
    plot(comparable, output / "comparison.png", recall_fields[-1] if recall_fields else "recall_at_5")
    return output
