import pandas as pd
from typing import Dict, Any, List, Tuple


def process_energy_logs(profiler_cache_path: str) -> Dict[str, Any]:
    try:
        raw_df = pd.read_csv(
            profiler_cache_path,
            header=None,
            names=["gpu_id", "timestamp", "power", "memory", "record_step"],
            on_bad_lines="skip",
        )
    except pd.errors.EmptyDataError:
        print("Warning: Profiler cache file is empty.")
        return _empty_result()

    raw_df = _drop_header_rows(raw_df)
    raw_df = _cast_dataframe_types(raw_df)

    markers_df = raw_df[raw_df["gpu_id"] == -1].copy().reset_index(drop=True)
    power_df = raw_df[raw_df["gpu_id"] >= 0].copy().reset_index(drop=True)

    if markers_df.empty:
        print("Warning: no marker rows found in profiler cache.")
        return _empty_result()

    if power_df.empty:
        return _summary_without_power(markers_df)

    intervals = _build_power_intervals(power_df, markers_df)

    adapter_summary = _aggregate_per_adapter(markers_df, intervals)

    step_entries = _aggregate_steps(power_df, markers_df, intervals)

    global_duration = (markers_df["timestamp"].iloc[-1] - markers_df["timestamp"].iloc[0]).total_seconds()
    total_energy = sum(v["total_energy_joules"] for v in step_entries.values())

    energy_summary = {
        "per_adapter": adapter_summary,
        "total": {"duration_seconds": global_duration, "total_energy_joules": total_energy},
    }

    return {"results": step_entries, "summary": energy_summary}


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

def _empty_result() -> Dict[str, Any]:
    return {
        "results": {},
        "summary": {"per_adapter": {}, "total": {"duration_seconds": 0.0, "total_energy_joules": 0.0}},
    }


def _drop_header_rows(df: pd.DataFrame) -> pd.DataFrame:
    mask_header_rows = (
        (df["gpu_id"].astype(str).str.lower() == "gpu_id")
        | (df["timestamp"].astype(str).str.lower() == "timestamp")
        | (df["power"].astype(str).str.lower() == "power")
    )
    return df.loc[~mask_header_rows].reset_index(drop=True)


def _cast_dataframe_types(df: pd.DataFrame) -> pd.DataFrame:
    df["gpu_id"] = pd.to_numeric(df["gpu_id"], errors="coerce").fillna(-1).astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["power"] = pd.to_numeric(df["power"], errors="coerce")
    df["memory"] = pd.to_numeric(df["memory"], errors="coerce")
    df["record_step"] = df["record_step"].astype(str)
    return df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def _summary_without_power(markers_df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "results": {},
        "summary": {
            "per_adapter": {},
            "total": {
                "duration_seconds": (markers_df["timestamp"].iloc[-1] - markers_df["timestamp"].iloc[0]).total_seconds(),
                "total_energy_joules": 0.0,
            },
        },
    }


def _build_power_intervals(power_df: pd.DataFrame, markers_df: pd.DataFrame) -> List[Tuple[pd.Timestamp, pd.Timestamp, float]]:
    power_df = power_df.sort_values("timestamp").reset_index(drop=True)
    power_df["next_ts"] = power_df["timestamp"].shift(-1)
    last_marker_ts = markers_df["timestamp"].iloc[-1]
    power_df["next_ts"] = power_df["next_ts"].fillna(last_marker_ts)

    intervals = []
    for _, row in power_df.iterrows():
        start, end = row["timestamp"], row["next_ts"]
        if pd.isna(start) or pd.isna(end) or end <= start:
            continue
        power = max(float(row["power"]) if not pd.isna(row["power"]) else 0.0, 0.0)
        intervals.append((start.to_pydatetime(), end.to_pydatetime(), power))
    return intervals


def _overlap_seconds(a_start, a_end, b_start, b_end) -> float:
    latest_start = max(a_start, b_start)
    earliest_end = min(a_end, b_end)
    delta = (earliest_end - latest_start).total_seconds()
    return max(0.0, delta)


def _aggregate_per_adapter(markers_df: pd.DataFrame, intervals: List[Tuple]) -> Dict[str, Dict[str, float]]:
    adapter_summary = {}
    start_mask = markers_df["record_step"].str.startswith("start_merging_method_")
    start_indices = markers_df.index[start_mask].tolist()

    for idx_pos, idx in enumerate(start_indices):
        start_ts = markers_df.loc[idx, "timestamp"].to_pydatetime()
        end_ts = (
            markers_df.loc[start_indices[idx_pos + 1], "timestamp"].to_pydatetime()
            if idx_pos + 1 < len(start_indices)
            else markers_df["timestamp"].iloc[-1].to_pydatetime()
        )

        energy = sum(p * _overlap_seconds(int_start, int_end, start_ts, end_ts) for int_start, int_end, p in intervals)
        duration = (end_ts - start_ts).total_seconds()

        adapter_key = markers_df.loc[idx, "record_step"].replace("start_merging_method_", "", 1)
        adapter_summary[adapter_key] = {"duration_seconds": duration, "total_energy_joules": energy}

    return adapter_summary


def _aggregate_steps(power_df: pd.DataFrame, markers_df: pd.DataFrame, intervals: List[Tuple]) -> Dict[str, Dict[str, Any]]:
    unset_rows = power_df[power_df["record_step"] == "__unset__"].reset_index(drop=True)
    step_entries = {}

    if unset_rows.empty:
        return step_entries

    last_marker_ts = markers_df["timestamp"].iloc[-1]

    for i in range(len(unset_rows)):
        start_ts = unset_rows.loc[i, "timestamp"].to_pydatetime()
        end_ts = (
            unset_rows.loc[i + 1, "timestamp"].to_pydatetime()
            if i + 1 < len(unset_rows)
            else last_marker_ts.to_pydatetime()
        )

        energy = sum(p * _overlap_seconds(int_start, int_end, start_ts, end_ts) for int_start, int_end, p in intervals)
        duration = (end_ts - start_ts).total_seconds()

        contained_markers = markers_df[
            (markers_df["timestamp"] >= pd.Timestamp(start_ts)) & (markers_df["timestamp"] < pd.Timestamp(end_ts))
        ]["record_step"].tolist()

        step_entries[f"step_{i + 1}"] = {
            "duration_seconds": duration,
            "total_energy_joules": energy,
            "steps": contained_markers,
        }

    return step_entries
