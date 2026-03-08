from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

import datetime



def _norm_col(s: str) -> str:
    return (
        str(s)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("__", "_")
    )


def _parse_time_like(x) -> Optional[pd.Timestamp]:
    """
    Accepts:
      - datetime
      - pandas Timestamp
      - python time (datetime.time)
      - strings like "14:23:01" or "2025-12-17 14:23:01"
    Returns a pandas Timestamp, or None.
    """
    if x is None or (isinstance(x, float) and pd.isna(x)) or (isinstance(x, str) and x.strip() == ""):
        return None

    # datetime.time (from Excel)
    if isinstance(x, datetime.time):
        return pd.Timestamp(year=1900, month=1, day=1, hour=x.hour, minute=x.minute, second=x.second)

    try:
        return pd.to_datetime(x)
    except Exception:
        return None

def combine_date_time(date_val, time_val) -> Optional[pd.Timestamp]:
    """
    Combine a date (from scenario_log) + a time-of-day (from event_log) into one Timestamp.
    If time_val already has a date, it's returned as-is.
    """
    t = _parse_time_like(time_val)
    if t is None:
        return None
    # If time_val already had a date component (not 1900/1970), keep it.
    if t.year >= 2000 and not (str(time_val).count(":") == 2 and "-" not in str(time_val)):
        return t

    d = _parse_time_like(date_val)
    if d is None:
        return None
    return pd.Timestamp(year=d.year, month=d.month, day=d.day, hour=t.hour, minute=t.minute, second=t.second)


@dataclass(frozen=True)
class Logs:
    scenario: pd.DataFrame
    event: pd.DataFrame


def load_logs(xlsx_path: Path, scenario_sheet: str = "scenario_log", event_sheet: str = "event_log") -> Logs:
    """
    Loads and lightly normalizes both log tables.
    """
    scenario = pd.read_excel(xlsx_path, sheet_name=scenario_sheet)
    event = pd.read_excel(xlsx_path, sheet_name=event_sheet)

    scenario.columns = [_norm_col(c) for c in scenario.columns]
    event.columns = [_norm_col(c) for c in event.columns]
    # Basic expected columns
    if "scenario_id" not in scenario.columns:
        # Some sheets store scenario_id in the first unnamed column (e.g., " ")
        first = scenario.columns[0]
        if str(first).strip() == "" or str(first).strip().lower() in {"unnamed: 0", " ", "nan"}:
            scenario = scenario.rename(columns={first: "scenario_id"})
        else:
            # try rename if values look like S01/M01 etc
            cand = scenario.columns[0]
            scenario = scenario.rename(columns={cand: "scenario_id"})
    if "scenario_id" not in scenario.columns:
        raise ValueError("scenario_log missing 'scenario_id' column after normalization")
    if "scenario_id" not in event.columns:
        raise ValueError("event_log missing 'scenario_id' column")

    # Parse datetimes if present
    # scenario_log typically has: date, start_time, end_time
    if "date" in scenario.columns:
        scenario["date"] = pd.to_datetime(scenario["date"], errors="coerce").dt.date

    # Keep raw times, but also make absolute datetimes for QA/reference
    if "start_time" in scenario.columns and "date" in scenario.columns:
        scenario["start_dt"] = scenario.apply(lambda r: combine_date_time(r.get("date"), r.get("start_time")), axis=1)
    if "end_time" in scenario.columns and "date" in scenario.columns:
        scenario["end_dt"] = scenario.apply(lambda r: combine_date_time(r.get("date"), r.get("end_time")), axis=1)

    # event_log typically has: appliance_name, mode, on_time, off_time
    if "date" in scenario.columns and "on_time" in event.columns:
        # map scenario date onto events
        date_map = scenario.set_index("scenario_id")["date"].to_dict()
        event["date"] = event["scenario_id"].map(date_map)
        event["on_dt"] = event.apply(lambda r: combine_date_time(r.get("date"), r.get("on_time")), axis=1)
    if "date" in scenario.columns and "off_time" in event.columns:
        date_map = scenario.set_index("scenario_id")["date"].to_dict()
        event["date"] = event["scenario_id"].map(date_map)
        event["off_dt"] = event.apply(lambda r: combine_date_time(r.get("date"), r.get("off_time")), axis=1)

    return Logs(scenario=scenario, event=event)
