from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd


def _safe_slug(s: str) -> str:
    s = str(s).strip().lower()
    s = s.replace(" ", "_").replace("-", "_").replace("/", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s


def build_label_windows(event_df: pd.DataFrame, scenario_id: str) -> List[Dict]:
    """
    Returns list of dicts:
      {appliance_key, mode, on_dt, off_dt}
    """
    ev = event_df[event_df["scenario_id"] == scenario_id].copy()
    if len(ev) == 0:
        return []
    out = []
    for _, r in ev.iterrows():
        name = r.get("appliance_name")
        if pd.isna(name):
            continue
        key = _safe_slug(name)
        out.append(
            dict(
                appliance_key=key,
                appliance_name=str(name),
                mode=None if pd.isna(r.get("mode")) else str(r.get("mode")),
                on_dt=r.get("on_dt"),
                off_dt=r.get("off_dt"),
            )
        )
    return out


def apply_labels(metrics_df: pd.DataFrame, label_windows: List[Dict]) -> pd.DataFrame:
    """
    Expects metrics_df to have 't_abs' Timestamp column.
    Adds one y_<appliance_key> column per appliance with values 0/1.
    """
    out = metrics_df.copy()
    if "t_abs" not in out.columns:
        raise ValueError("metrics_df missing t_abs")

    t = pd.to_datetime(out["t_abs"], errors="coerce")
    for w in label_windows:
        key = w["appliance_key"]
        col = f"y_{key}"
        on_dt = w.get("on_dt")
        off_dt = w.get("off_dt")
        if on_dt is None or pd.isna(on_dt) or off_dt is None or pd.isna(off_dt):
            out[col] = 0
            continue

        on_dt = pd.to_datetime(on_dt)
        off_dt = pd.to_datetime(off_dt)

        # handle off_dt earlier than on_dt (crossing midnight)
        if off_dt < on_dt:
            off_dt = off_dt + pd.Timedelta(days=1)

        out[col] = ((t >= on_dt) & (t < off_dt)).astype(int)

    return out
