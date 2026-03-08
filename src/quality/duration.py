from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class DurationCheck:
    scenario_id: str
    log_duration_sec: Optional[float]
    metrics_duration_sec: Optional[float]
    delta_sec: Optional[float]
    status: str  # ok/warn/fail


def check_duration(manifest_row: pd.Series, warn_threshold_sec: float = 15.0, fail_threshold_sec: float = 60.0) -> DurationCheck:
    sid = str(manifest_row.get("scenario_id"))
    log_start = pd.to_datetime(manifest_row.get("log_start_dt"), errors="coerce")
    log_end = pd.to_datetime(manifest_row.get("log_end_dt"), errors="coerce")
    m_start = pd.to_datetime(manifest_row.get("metrics_start_ts"), errors="coerce")
    m_end = pd.to_datetime(manifest_row.get("metrics_end_ts"), errors="coerce")

    log_d = None
    if pd.notna(log_start) and pd.notna(log_end):
        log_d = (log_end - log_start).total_seconds()

    met_d = None
    if pd.notna(m_start) and pd.notna(m_end):
        met_d = (m_end - m_start).total_seconds() + float(manifest_row.get("chunk_seconds", 0))

    delta = None
    status = "ok"
    if log_d is not None and met_d is not None:
        delta = met_d - log_d
        if abs(delta) > fail_threshold_sec:
            status = "fail"
        elif abs(delta) > warn_threshold_sec:
            status = "warn"

    return DurationCheck(
        scenario_id=sid,
        log_duration_sec=log_d,
        metrics_duration_sec=met_d,
        delta_sec=delta,
        status=status,
    )
