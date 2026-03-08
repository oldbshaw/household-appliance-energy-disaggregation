from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
import re


SCENARIO_RE = re.compile(r"^(?P<scenario>[SM]\d+)_")
TS_RE = re.compile(r"(?P<ts>\d{14})")
SR_RE = re.compile(r"(?P<sr>\d{2,3})K", re.IGNORECASE)


def parse_scenario_id(filename: str) -> Optional[str]:
    m = SCENARIO_RE.search(str(filename))
    return m.group("scenario") if m else None


def parse_chunk_timestamp(filename: str) -> Optional[pd.Timestamp]:
    m = TS_RE.search(str(filename))
    if not m:
        return None
    return pd.to_datetime(m.group("ts"), format="%Y%m%d%H%M%S", errors="coerce")


def parse_sample_rate_hz(filename: str) -> Optional[int]:
    """
    Tries to parse '200K' -> 200_000 Hz.
    """
    m = SR_RE.search(str(filename))
    if not m:
        return None
    return int(m.group("sr")) * 1000


@dataclass(frozen=True)
class ScenarioMetricsInfo:
    scenario_id: str
    source_csv: Path
    n_rows: int
    n_chunks: int
    rows_per_chunk: int
    chunk_seconds: float
    dt_seconds: float
    start_ts: Optional[pd.Timestamp]
    end_ts: Optional[pd.Timestamp]


def discover_metrics_csvs(metrics_root: Path) -> List[Path]:
    return sorted([p for p in metrics_root.rglob("*.csv") if "__MACOSX" not in str(p)])


def read_metrics(csv_path: Path, usecols: Optional[List[str]] = None) -> pd.DataFrame:
    return pd.read_csv(csv_path, usecols=usecols)


def split_by_scenario(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    if "filename" not in df.columns:
        raise ValueError("metrics df missing 'filename' column")
    scenario_series = df["filename"].astype(str).map(parse_scenario_id)
    df = df.copy()
    df["scenario_id"] = scenario_series
    out: Dict[str, pd.DataFrame] = {}
    for sid, g in df.groupby("scenario_id", dropna=True):
        out[str(sid)] = g.drop(columns=["scenario_id"])
    return out


def infer_timing(df: pd.DataFrame, default_chunk_seconds: float = 7.0, default_rows_per_chunk: int = 700) -> Tuple[float, int, float]:
    """
    Returns (chunk_seconds, rows_per_chunk, dt_seconds).
    Uses chunk timestamp diffs if available, else falls back to defaults.
    """
    if "filename" not in df.columns or "segment_num" not in df.columns:
        return default_chunk_seconds, default_rows_per_chunk, default_chunk_seconds / default_rows_per_chunk

    # rows_per_chunk: assume segment_num runs 1..N inside each raw chunk
    try:
        rows_per_chunk = int(pd.Series(df["segment_num"]).dropna().max())
        if rows_per_chunk <= 0:
            rows_per_chunk = default_rows_per_chunk
    except Exception:
        rows_per_chunk = default_rows_per_chunk

    # chunk_seconds: median diff between consecutive chunk timestamps
    fn = df["filename"].astype(str)
    uniq_fn = fn.drop_duplicates()
    ts = uniq_fn.map(parse_chunk_timestamp)
    unique = pd.DataFrame({"filename": uniq_fn, "ts": ts}).drop_duplicates()
    unique = unique.dropna(subset=["ts"]).sort_values("ts")
    if len(unique) >= 2:
        diffs = unique["ts"].diff().dt.total_seconds().dropna()
        # drop weird diffs (e.g., 0) by filtering to positive diffs
        diffs = diffs[diffs > 0]
        if len(diffs) > 0:
            chunk_seconds = float(diffs.median())
        else:
            chunk_seconds = default_chunk_seconds
    else:
        chunk_seconds = default_chunk_seconds

    dt = chunk_seconds / float(rows_per_chunk)
    return chunk_seconds, rows_per_chunk, dt


def add_row_timestamp(df: pd.DataFrame, *, chunk_seconds: float, rows_per_chunk: int, dt_seconds: float) -> pd.DataFrame:
    """
    Adds:
      - chunk_ts (Timestamp)
      - t_abs (Timestamp)
      - t_rel_sec (float) relative to first chunk in scenario
    This uses filename embedded timestamps (more reliable than scenario_log start_time).
    """
    out = df.copy()
    out["chunk_ts"] = out["filename"].astype(str).map(parse_chunk_timestamp)

    # If chunk_ts missing, fall back to sequential chunk index * chunk_seconds
    if out["chunk_ts"].isna().all():
        # build pseudo chunk index by when segment_num resets (hard); fallback: assume already ordered
        out["t_rel_sec"] = (out.index.astype(float)) * dt_seconds
        out["t_abs"] = pd.NaT
        return out

    # chunk_start_offset relative to first chunk
    first_ts = out["chunk_ts"].dropna().min()
    out["chunk_offset_sec"] = (out["chunk_ts"] - first_ts).dt.total_seconds()

    # segment_num is 1-indexed
    seg = pd.to_numeric(out["segment_num"], errors="coerce").fillna(1).astype(int)
    out["t_rel_sec"] = out["chunk_offset_sec"] + (seg - 1) * dt_seconds
    out["t_abs"] = out["chunk_ts"] + pd.to_timedelta((seg - 1) * dt_seconds, unit="s")

    return out


def summarize_scenario(csv_path: Path) -> List[ScenarioMetricsInfo]:
    """
    Reads a metrics CSV and returns one ScenarioMetricsInfo per scenario_id found inside it.
    """
    df = read_metrics(csv_path, usecols=["filename", "segment_num"])
    parts = split_by_scenario(df)
    infos: List[ScenarioMetricsInfo] = []
    for sid, g in parts.items():
        chunk_seconds, rows_per_chunk, dt = infer_timing(g)
        # chunk count = number of distinct raw chunk files
        n_chunks = g["filename"].nunique()
        n_rows = len(g)

        uniq = g["filename"].astype(str).drop_duplicates()
        ts = uniq.map(parse_chunk_timestamp)
        start_ts = ts.dropna().min() if ts.notna().any() else None
        end_ts = ts.dropna().max() if ts.notna().any() else None

        infos.append(
            ScenarioMetricsInfo(
                scenario_id=sid,
                source_csv=csv_path,
                n_rows=n_rows,
                n_chunks=int(n_chunks),
                rows_per_chunk=int(rows_per_chunk),
                chunk_seconds=float(chunk_seconds),
                dt_seconds=float(dt),
                start_ts=start_ts,
                end_ts=end_ts,
            )
        )
    return infos
