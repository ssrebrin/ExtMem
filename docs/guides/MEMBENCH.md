# MemBench retrieval benchmark

The default benchmark scenario evaluates Qdrant retrieval on **FirstAgent /
Single-hop** from MemBench's `Categorical data`. Both `roles` and `events`
trajectories are included. Each MemBench `target_step_id` identifies a relevant
conversation turn; searches are filtered to the same trajectory, so memories
from other examples cannot be returned.

Prepare the scenario from the authors' archive:

```powershell
python -m pip install gdown
python run.py fetch-membench
```

For a local archive use `python run.py fetch-membench --archive "path/to/Membenchdata.zip"`.
The command verifies and extracts the scenario to
`data/membench/Categorical data/FirstAgent/Single-hop.json`.

## Run

Start Qdrant, install the project dependencies if needed, then run:

```powershell
python run.py benchmark
```

Settings are read from `configs/benchmark.json`. Use `--config <path>` to select
another JSON config. Set `"backend": "bm25"` in a copy of the config to evaluate
lexical search on the same trajectories. For a smaller smoke run,
`--limit-queries 5` evaluates only the first five queries but still indexes the
complete selected corpus.

## Metrics and output

Recall@k is the number of relevant retrieved turns among the first k divided by
the number of relevant turns. Precision@k is the number of relevant turns among
the first k divided by k. MRR is the reciprocal rank of the first relevant turn.
The per-query table includes scores for each configured k.

Every launch creates a new, numerically incremented, timestamped directory
under `results/`, for example:

```text
results/
  0001_20261106_164455/
    config.json
    metadata.json
    summary.csv
    01_firstagent_single_hop/
      summary.csv
      qdrant/
        per_query.csv
        summary.csv
```

The summary tables report separate `roles` and `events` aggregates as well as
the overall scenario score. The temporary index is removed after the run.
Result files and run configuration remain on disk.
