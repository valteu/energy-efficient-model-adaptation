import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numbers
import re

JSON_PREFS = [
    "final_summary_with_energy.json",
    "results.json",
    "experiment_config.json",
]


def find_file_recursive(root: Path, filename: str) -> Optional[Path]:
    matches = list(root.rglob(filename))
    return matches[0] if matches else None


def is_number(x: Any) -> bool:
    return isinstance(x, numbers.Number)


def normalize_key(k: str) -> str:
    return k.replace(".", "_").replace(" ", "_")


def recurse_extract(obj: Any,
                    metrics: Dict[str, float],
                    rouge_metrics: Dict[str, float],
                    energies: Dict[str, Optional[float]],
                    path: List[str]):
    if isinstance(obj, dict):
        for k, v in obj.items():
            lower_k = k.lower() if isinstance(k, str) else ""
            # Performance scalar keys
            if isinstance(k, str) and (k.endswith("_acc_score") or k == "summary"):
                if is_number(v):
                    metrics[normalize_key(k)] = float(v)
            # Direct rouge blocks
            if isinstance(k, str) and re.match(r'^(rouge\d*|rougel)$', k, flags=re.IGNORECASE):
                if isinstance(v, dict):
                    fm = v.get("fmeasure")
                    if is_number(fm):
                        col = f"{k}_fmeasure"
                        rouge_metrics[normalize_key(col)] = float(fm)
            # Energy patterns (common names)
            if isinstance(k, str):
                if lower_k in ("energy", "energy_total", "energy_summary") and is_number(v):
                    energies["energy_total"] = float(v)
                if lower_k == "energy" and isinstance(v, dict):
                    # children will be handled when recursing
                    pass
                if lower_k in ("train_energy", "traineval_energy") and is_number(v):
                    energies["energy_train"] = float(v)
                if lower_k in ("eval_energy", "evaluation_energy") and is_number(v):
                    energies["energy_eval"] = float(v)
                if lower_k.endswith("_energy") and is_number(v):
                    if "train" in lower_k:
                        energies["energy_train"] = float(v)
                    elif "eval" in lower_k:
                        energies["energy_eval"] = float(v)
                    else:
                        energies.setdefault("energy_total", float(v))
                # direct keys 'train' or 'eval' that are numeric might be energies in some files
                if lower_k == "train" and is_number(v):
                    # careful: only set if these look like big numbers or obviously energy; we set anyway per-user request
                    energies.setdefault("energy_train", float(v))
                if lower_k == "eval" and is_number(v):
                    energies.setdefault("energy_eval", float(v))

            # Recurse
            recurse_extract(v, metrics, rouge_metrics, energies, path + [str(k)])
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            recurse_extract(item, metrics, rouge_metrics, energies, path + [f"[{i}]"])
    # Scalars nothing to do here


def extract_from_json_file(path: Path) -> Dict[str, Any]:
    try:
        raw = json.loads(path.read_text())
    except Exception as e:
        raise RuntimeError(f"Failed to parse {path}: {e}")

    metrics: Dict[str, float] = {}
    rouge_metrics: Dict[str, float] = {}
    energies = {"energy_total": None, "energy_train": None, "energy_eval": None}
    scenario = None

    # quick common top-level scenario detection
    if isinstance(raw, dict):
        if "scenario" in raw and isinstance(raw["scenario"], str):
            scenario = raw["scenario"]
        elif "dataset" in raw and isinstance(raw["dataset"], str):
            scenario = raw["dataset"]

    # recursive scenario finder
    def find_scenario(obj: Any) -> Optional[str]:
        if isinstance(obj, dict):
            if "scenario" in obj and isinstance(obj["scenario"], str):
                return obj["scenario"]
            if "dataset" in obj and isinstance(obj["dataset"], str):
                return obj["dataset"]
            for v in obj.values():
                res = find_scenario(v)
                if res:
                    return res
        elif isinstance(obj, list):
            for item in obj:
                res = find_scenario(item)
                if res:
                    return res
        return None

    sc = find_scenario(raw)
    if sc:
        scenario = sc

    recurse_extract(raw, metrics, rouge_metrics, energies, [])

    # check explicit patterns (final_summary_with_energy etc.)
    if isinstance(raw, dict):
        ec = raw.get("energy_consumption")
        if isinstance(ec, dict):
            e = ec.get("energy")
            if is_number(e):
                energies["energy_total"] = float(e)
        en = raw.get("energy")
        if is_number(en):
            energies["energy_total"] = float(en)
        if isinstance(en, dict):
            if is_number(en.get("total")):
                energies["energy_total"] = float(en.get("total"))
            if is_number(en.get("train")):
                energies["energy_train"] = float(en.get("train"))
            if is_number(en.get("eval")):
                energies["energy_eval"] = float(en.get("eval"))
        if is_number(raw.get("train_energy")):
            energies["energy_train"] = float(raw.get("train_energy"))
        if is_number(raw.get("eval_energy")):
            energies["energy_eval"] = float(raw.get("eval_energy"))
        if is_number(raw.get("energy_summary")):
            energies["energy_total"] = float(raw.get("energy_summary"))

    # merge rouge into metrics
    merged_metrics = dict(metrics)
    for k, v in rouge_metrics.items():
        merged_metrics[k] = v

    out: Dict[str, Any] = {}
    out["scenario_from_json"] = scenario  # keep JSON scenario if present (we'll override later by name-based extraction)
    # add any found energies
    if energies["energy_total"] is not None:
        out["energy_total"] = energies["energy_total"]
    if energies["energy_train"] is not None:
        out["energy_train"] = energies["energy_train"]
    if energies["energy_eval"] is not None:
        out["energy_eval"] = energies["energy_eval"]
    # add metrics
    out.update(merged_metrics)
    return out


def discover_and_extract(model_dir: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    for fname in JSON_PREFS:
        f = find_file_recursive(model_dir, fname)
        if f:
            try:
                extracted = extract_from_json_file(f)
                return extracted, str(f)
            except Exception as e:
                print(f"Error parsing {f}: {e}", file=sys.stderr)
                return None, str(f)
    return None, None


def scenario_from_dirname(name: str) -> str:
    parts = name.split("_")
    if len(parts) >= 2:
        if ("lr0" in parts[-1].lower() or "bo" in parts[-1].lower() or "grid" in parts[-1].lower() or "ng" in parts[-1].lower()) and len(parts) >= 3:
            return "_".join(parts[-3:-1])
        return "_".join(parts[-2:])
    else:
        return name


def normalize_rows(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    all_keys = set()
    for r in rows:
        all_keys.update(r.keys())
    base_cols = ["model", "scenario", "scenario_from_json", "energy_total", "energy_train", "energy_eval", "final_energy"]
    metric_cols = sorted([k for k in all_keys if k not in base_cols])
    cols = base_cols + metric_cols
    df = pd.DataFrame(rows)
    # ensure all columns exist
    for c in cols:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[cols]
    return df


def compute_final_energy(df: pd.DataFrame) -> pd.Series:
    # treat NaN as 0 for the sum of train+eval, but don't treat both missing as 0 producing spurious final_energy:
    # We'll compute:
    #   sum_train_eval = (energy_train.fillna(0) + energy_eval.fillna(0))
    #   final = max(energy_total (if present else -inf), sum_train_eval (if at least one of train/eval present else NaN))
    import numpy as np
    energy_total = pd.to_numeric(df["energy_total"], errors="coerce")
    energy_train = pd.to_numeric(df["energy_train"], errors="coerce")
    energy_eval = pd.to_numeric(df["energy_eval"], errors="coerce")

    # sum, treating NaN as 0, but we'll mark rows where both were NaN
    train_eval_sum = (energy_train.fillna(0) + energy_eval.fillna(0))
    both_missing = energy_train.isna() & energy_eval.isna()
    train_eval_sum[both_missing] = pd.NA  # if both missing, don't consider the sum

    # For comparison, treat missing energy_total as NaN. final = max of the non-NA values, else NA
    final_vals = []
    for et, se in zip(energy_total, train_eval_sum):
        candidates = []
        if not pd.isna(et):
            candidates.append(et)
        if not pd.isna(se):
            candidates.append(se)
        if candidates:
            final_vals.append(max(candidates))
        else:
            final_vals.append(pd.NA)
    return pd.Series(final_vals, index=df.index)


def main():
    p = argparse.ArgumentParser(description="Summarize model JSONs (v3).")
    p.add_argument("--out", "-o", default="summary.csv", help="Output CSV path for full summary")
    args = p.parse_args()

    root = Path("/sc/projects/sci-herbrich/chair/lora-bp/valentin.teutschbein/merged")
    if not root.exists() or not root.is_dir():
        print(f"Root {root} does not exist or is not a directory.", file=sys.stderr)
        sys.exit(2)

    model_dirs = [d for d in sorted(root.iterdir()) if d.is_dir()]
    rows: List[Dict[str, Any]] = []
    missing_json_models: List[str] = []
    skipped_old: List[str] = []

    for md in model_dirs:
        if md.name.lower() == "old":
            print(f"SKIPPING 'old' directory: {md}")
            skipped_old.append(str(md))
            continue
        if "soups" in md.name.lower() and "lr0.0005" not in md.name.lower():
            print(f"SKIPPING 'soups' directory without lr0.001: {md}")
            continue

        extracted, src = discover_and_extract(md)
        if extracted is None:
            print(f"NO_JSON_FOUND: {md}")
            missing_json_models.append(str(md))
            # still add a row with model name and scenario from dirname for completeness
            row = {"model": md.name}
            row["scenario"] = scenario_from_dirname(md.name)
            rows.append(row)
            continue

        # build row
        row: Dict[str, Any] = {"model": md.name}
        # scenario extracted from dirname (overrides any json scenario as requested)
        row["scenario"] = scenario_from_dirname(md.name)
        # keep scenario found in json for reference
        row["scenario_from_json"] = extracted.get("scenario_from_json")
        # energies & metrics from extracted (may be missing)
        for k in ("energy_total", "energy_train", "energy_eval"):
            if k in extracted:
                row[k] = extracted[k]
        # include all other extracted keys (metrics)
        for k, v in extracted.items():
            if k in ("energy_total", "energy_train", "energy_eval", "scenario_from_json"):
                continue
            # add metric columns (string keys)
            row[k] = v
        rows.append(row)

    if not rows:
        print("No model directories found.", file=sys.stderr)
        sys.exit(1)

    df = normalize_rows(rows)
    # compute final_energy column
    df["final_energy"] = compute_final_energy(df)

    # Save full CSV
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = df.sort_values(by=["scenario", "model"], na_position="last")
    # drop columns: scenario_from_json, energy_total
    df = df.drop(columns=["scenario_from_json", "energy_total"])
    # if no rougeL_fmeasure column and no summary, calculate summary as average of all existing accuracy scores
    for row_idx, row in df.iterrows():
        if pd.isna(row.get("summary")) and pd.isna(row.get("rougeL_fmeasure")):
            acc_cols = [col for col in df.columns if col.endswith("_acc_score") and pd.notna(row[col])]
            if acc_cols:
                avg_acc = row[acc_cols].mean()
                df.at[row_idx, "summary"] = avg_acc
    df.to_csv(out_path, index=False)
    print(f"Wrote full summary CSV to: {out_path.resolve()}")

    # Group by scenario and write per-scenario CSVs
    grouped = df.groupby("scenario", dropna=False)
    out_prefix = out_path.with_suffix("").name  # base name without extension
    out_dir = out_path.parent

    print("\nPer-scenario files:")
    for scenario, group in grouped:
        safe_scenario = str(scenario) if pd.notna(scenario) else "unknown_scenario"
        filename = f"{out_prefix}_{safe_scenario}.csv"
        group_out = out_dir / filename
        group.to_csv(group_out, index=False)
        print(f" - {safe_scenario}: {len(group)} rows -> {group_out.resolve()}")

    # Print summary counts
    print("\nScenario counts:")
    print(grouped.size().to_string())

    if missing_json_models:
        print("\nModels without any expected JSON (printed above):")
        for m in missing_json_models:
            print(" -", m)
    if skipped_old:
        print("\nSkipped 'old' directory:")
        for s in skipped_old:
            print(" -", s)

    # Preview
    print("\nPreview (first 10 rows):")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
