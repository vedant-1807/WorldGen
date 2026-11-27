"""Dump every MLflow run of the WorldGen experiments to artifacts/mlflow_runs.csv (params, metrics, timing)."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402

exps = [e for e in mlflow.search_experiments() if e.name.startswith("wg-")]
df = mlflow.search_runs(experiment_ids=[e.experiment_id for e in exps])
if not df.empty:
    names = {e.experiment_id: e.name for e in exps}
    df.insert(0, "experiment", df["experiment_id"].map(names))
    keep = [c for c in df.columns if c in ("experiment", "run_id", "start_time", "end_time", "status") or c.startswith(("params.", "metrics.", "tags.mlflow.runName"))]
    df = df[keep].sort_values(["experiment", "start_time"])
Path("artifacts").mkdir(exist_ok=True)
df.to_csv("artifacts/mlflow_runs.csv", index=False)
print(f"{len(df)} runs across {len(exps)} experiments -> artifacts/mlflow_runs.csv")
