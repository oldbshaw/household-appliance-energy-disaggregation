from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from ..io.logs import load_logs
from ..io.metrics import add_row_timestamp, read_metrics, split_by_scenario, infer_timing
from ..labels.labeler import build_label_windows, apply_labels


DROP_REACTIVE_DEFAULT = True


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a couple of safe derived features.
    """
    out = df.copy()
    # Apparent power S = Vrms * Irms
    if "voltage_rms" in out.columns and "current_rms" in out.columns:
        out["apparent_power"] = pd.to_numeric(out["voltage_rms"], errors="coerce") * pd.to_numeric(out["current_rms"], errors="coerce")
    # Power factor PF = P / S (clip to [-1, 1])
    if "active_power" in out.columns and "apparent_power" in out.columns:
        S = pd.to_numeric(out["apparent_power"], errors="coerce")
        P = pd.to_numeric(out["active_power"], errors="coerce")
        out["power_factor"] = (P / S).clip(-1, 1)
    return out


def build_master_dataset(
    *,
    xlsx_path: Path,
    metrics_root: Path,
    out_path: Path,
    keep_reactive: bool = False,
) -> pd.DataFrame:
    logs = load_logs(xlsx_path)
    scenario_log = logs.scenario
    event_log = logs.event

    # Scan all csvs, split to scenario-level frames, label, and append
    parts: List[pd.DataFrame] = []
    csvs = sorted([p for p in metrics_root.rglob("*.csv") if "__MACOSX" not in str(p)])

    for csv_path in csvs:
        raw = read_metrics(csv_path)  # full file
        by_sid = split_by_scenario(raw)

        for sid, df in by_sid.items():
            # timing
            chunk_seconds, rows_per_chunk, dt = infer_timing(df)
            df = add_row_timestamp(df, chunk_seconds=chunk_seconds, rows_per_chunk=rows_per_chunk, dt_seconds=dt)

            # join metadata
            df.insert(0, "scenario_id", sid)
            df.insert(1, "source_csv", str(csv_path.relative_to(metrics_root)))

            # build labels
            windows = build_label_windows(event_log, sid)
            df = apply_labels(df, windows)

            # features
            df = add_basic_features(df)

            # drop unstable columns by default
            if not keep_reactive:
                for col in ["reactive_power_fft", "reactive_power_time"]:
                    if col in df.columns:
                        df = df.drop(columns=[col])

            parts.append(df)

    master = pd.concat(parts, ignore_index=True)

    # Save
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".parquet":
        master.to_parquet(out_path, index=False)
    else:
        master.to_csv(out_path, index=False)

    return master
