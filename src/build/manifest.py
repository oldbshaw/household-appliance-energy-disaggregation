from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from ..io.logs import load_logs
from ..io.metrics import discover_metrics_csvs, summarize_scenario


def build_manifest(
    *,
    xlsx_path: Path,
    metrics_root: Path,
    out_path: Path,
) -> pd.DataFrame:
    logs = load_logs(xlsx_path)
    scenario_log = logs.scenario
    event_log = logs.event

    # 1) discover all metrics csv files
    csvs = discover_metrics_csvs(metrics_root)

    rows = []
    for csv_path in csvs:
        infos = summarize_scenario(csv_path)
        for info in infos:
            sid = info.scenario_id
            srow = scenario_log[scenario_log["scenario_id"] == sid].head(1)
            scenario_type = srow["scenario_type"].iloc[0] if len(srow) and "scenario_type" in srow.columns else None
            circuit_number = srow["circuit_number"].iloc[0] if len(srow) and "circuit_number" in srow.columns else None
            start_dt = srow["start_dt"].iloc[0] if len(srow) and "start_dt" in srow.columns else None
            end_dt = srow["end_dt"].iloc[0] if len(srow) and "end_dt" in srow.columns else None

            ev = event_log[event_log["scenario_id"] == sid]
            appliances = ev["appliance_name"].dropna().astype(str).unique().tolist() if "appliance_name" in ev.columns else []
            modes = ev["mode"].dropna().astype(str).unique().tolist() if "mode" in ev.columns else []

            rows.append(
                dict(
                    scenario_id=sid,
                    scenario_type=scenario_type,
                    circuit_number=circuit_number,
                    source_csv=str(csv_path.relative_to(metrics_root)),
                    n_rows=info.n_rows,
                    n_chunks=info.n_chunks,
                    rows_per_chunk=info.rows_per_chunk,
                    chunk_seconds=info.chunk_seconds,
                    dt_seconds=info.dt_seconds,
                    metrics_start_ts=info.start_ts,
                    metrics_end_ts=info.end_ts,
                    log_start_dt=start_dt,
                    log_end_dt=end_dt,
                    appliances=";".join(appliances),
                    modes=";".join(modes),
                )
            )

    manifest = pd.DataFrame(rows).sort_values(["scenario_id", "source_csv"]).reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out_path, index=False)

    return manifest
