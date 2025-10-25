from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

csv_dir = Path("experiments/csvs/result")
output_dir = Path("experiments/plots")
output_dir.mkdir(parents=True, exist_ok=True)

task_types = ["qa", "nlu", "nlg"]
MODELS_TO_IGNORE = []

METHOD_NAME_MAP = {
    "svd": "SVD",
    "svd_ng": "SVD-NG",
    "linear": "Linear",
    "linear_ng": "Linear-NG",
    "cat": "CAT",
    "cat_ng": "CAT-NG",
    "dare_linear": "DARE-Linear",
    "dare_linear_ng": "DARE-Linear-NG",
    "magnitude_prune": "Magnitude-Prune",
    "magnitude_prune_ng": "Magnitude-Prune-NG",
    "dare_ties": "DARE-TIES",
    "dare_ties_ng": "DARE-TIES-NG",
    "ties": "TIES",
    "ties_ng": "TIES-NG",
    "lego": "LoRA-LEGO",
    "lego_ng": "LoRA-LEGO-NG",
    "lora_hub": "LoraHub",
    "lora_soups": "LoRA-Soups",
    "veraa_soups": "VeRA-A-Soups",
    "verab_soups": "VeRA-B-Soups",
    "vera_soups": "VeRA-Soups",
}

COLOR_HEX = [
    "#002a3e",
    "#60387a",
    "#e64767",
    "#ffa600",
    "#4661a3",
    # "#d1529d",
    # "#ff764a",
]

PLOT_MODEL_FILTER = ["soups", "lego", "ties", "hub"]

BAR_ORDER = [
    "Mixed FFT",
    "Linear",
    "Linear-NG",
    "CAT",
    "CAT-NG",
    "SVD",
    "SVD-NG",
    "Magnitude-Prune",
    "Magnitude-Prune-NG",
    "DARE-Linear",
    "DARE-Linear-NG",
    "DARE-TIES",
    "DARE-TIES-NG",
    "TIES",
    "TIES-NG",
    "LoRA-LEGO",
    "LoRA-LEGO-NG",
    "LoraHub",
    "LoRA-Soups",
    "VeRA-A-Soups",
    "VeRA-B-Soups",
    "VeRA-Soups",
]

_METHOD_NAME_MAP_LOWER = {k.lower(): v for k, v in METHOD_NAME_MAP.items()}


def extract_num_adapters(subscenario):
    if pd.isna(subscenario):
        return np.nan
    parts = str(subscenario).split('_')
    if len(parts) >= 2:
        try:
            return int(parts[-1])
        except ValueError:
            return np.nan
    return np.nan


def normalize_model_name(raw_name: str):
    if pd.isna(raw_name):
        return raw_name
    r = str(raw_name).lower()
    for k, pretty in _METHOD_NAME_MAP_LOWER.items():
        if r == k:
            return pretty
    for k, pretty in _METHOD_NAME_MAP_LOWER.items():
        if k in r:
            return pretty
    return str(raw_name).replace('_', ' ').title()


def task_metric_label(task_type):
    return "ROUGE-L F1" if task_type.lower() == "nlg" else "Accuracy"


def compute_agg(df, group_cols, value_col):
    agg = df.groupby(group_cols)[value_col].agg(['mean', 'sem', 'count']).reset_index()
    agg = agg.rename(columns={'mean': 'm', 'sem': 'se', 'count': 'n'})
    return agg


def process_task_data(task_type):
    csv_path = csv_dir / f"result_{task_type}.csv"
    if not csv_path.exists():
        print(f"[WARN] CSV not found: {csv_path}")
        return None
    df = pd.read_csv(csv_path)

    df['num_perfect_adapters'] = df['subscenario'].apply(extract_num_adapters)

    df['model_raw'] = df['model'].astype(str)
    df['model_display'] = df['model_raw'].apply(normalize_model_name)

    df = df[~df['model_raw'].str.lower().isin([m.lower() for m in MODELS_TO_IGNORE])]

    for c in ['summary', 'final_energy', 'subscenario']:
        if c not in df.columns:
            raise KeyError(f"Expected column '{c}' in {csv_path}; found: {df.columns.tolist()}")

    # --- map per-task Mixed FFT baseline to unified display name "Mixed FFT"
    baseline_pattern = f"{task_type}_ff_v1"
    baseline_mask = (
        df['subscenario'].astype(str).str.contains("baseline", case=False, na=False)
        | df['model_raw'].str.contains(baseline_pattern, case=False, na=False)
    )
    if baseline_mask.any():
        df.loc[baseline_mask, 'model_display'] = "Mixed FFT"
    else:
        print(f"[INFO] No Mixed FFT baseline found for task '{task_type}' (looking for '{baseline_pattern}').")

    base_mask = (
        (df['model_raw'].astype(str).str.lower() == 'basemodel')
    )
    if base_mask.any():
        df.loc[base_mask, 'model_display'] = "Base Model"
    return df


def should_plot_model(raw_model):
    if PLOT_MODEL_FILTER is None:
        return True
    r = raw_model.lower()
    return any(k.lower() in r for k in PLOT_MODEL_FILTER)


def plot_line_only(task_type, df):
    metric_label = task_metric_label(task_type)
    df_plot = df[df['num_perfect_adapters'].notna() & df['model_raw'].apply(should_plot_model)].copy()
    if df_plot.empty:
        print(f"[WARN] No rows match PLOT_MODEL_FILTER & numeric adapter counts for {task_type}. Try setting PLOT_MODEL_FILTER=None.")
    perf_agg = compute_agg(df_plot, ['model_display', 'num_perfect_adapters'], 'summary')

    models_present = sorted(perf_agg['model_display'].unique())

    fig, ax = plt.subplots(figsize=(5, 4))
    x_ticks = sorted(df_plot['num_perfect_adapters'].astype(int).unique()) if not df_plot.empty else []

    i = 0
    for m in models_present:
        if PLOT_MODEL_FILTER is not None:
            if not any(substr in m.lower() for substr in PLOT_MODEL_FILTER):
                continue
        if '-ng' in m.lower() or 'dare' in m.lower() or "vera-a" in m.lower() or "vera-b" in m.lower():
            continue

        i += 1
        sub = perf_agg[perf_agg['model_display'] == m]
        if sub.empty:
            continue
        xs = sub['num_perfect_adapters'].astype(int).values
        ys = sub['m'].values
        ys_se = sub['se'].values
        order = np.argsort(xs)
        xs, ys, ys_se = xs[order], ys[order], ys_se[order]
        ax.plot(xs, ys, marker='o', linewidth=2.0, label=m, color=COLOR_HEX[i % len(COLOR_HEX)])
        ax.fill_between(xs, ys - 1.96 * ys_se, ys + 1.96 * ys_se, alpha=0.18, color=COLOR_HEX[i % len(COLOR_HEX)])

    base_mask = df['model_raw'].str.contains('basemodel', case=False, na=False)
    task_lora_mask = (
        (df['model_raw'].str.contains('task', case=False, na=False) | df['subscenario'].astype(str).str.contains('task', case=False, na=False))
        & (df['model_raw'].str.contains('lora', case=False, na=False) | df['subscenario'].astype(str).str.contains('lora', case=False, na=False))
    )
    base_candidates = df[base_mask]
    task_lora_candidates = df[task_lora_mask]

    if not base_candidates.empty:
        base_val = base_candidates['summary'].mean()
        ax.axhline(base_val, color='k', linestyle='--', linewidth=2)
        if x_ticks:
            ax.text(x_ticks[-1], base_val, f"  Base Model = {round(base_val, 2)}", va='bottom', ha='right', fontsize=12, color='k', fontweight='bold')
    if not task_lora_candidates.empty:
        tl_val = task_lora_candidates['summary'].mean()
        ax.axhline(tl_val, color='k', linestyle='-', linewidth=2)
        if x_ticks:
            ax.text(x_ticks[0], tl_val, f"  Task LoRA = {round(tl_val, 2)}", va='bottom', ha='left', fontsize=12, color='k', fontweight='bold')
    ax.set_xlabel('# Perfect Adapters', fontsize=12)
    ax.set_ylabel(metric_label, fontsize=12)
    # set y limit to be 0.1 higher than task lora
    if not task_lora_candidates.empty and task_type == "nlg":
        ax.set_ylim(top=min(1.0, tl_val + 0.03))
    if not task_lora_candidates.empty and task_type == "nlu":
        ax.set_ylim(top=min(1.0, tl_val + 0.02))
    if not task_lora_candidates.empty and task_type == "qa":
        ax.set_ylim(top=min(1.0, tl_val + 0.01))
    if x_ticks:
        ax.set_xticks(x_ticks)
    ax.grid(alpha=0.35)
    handles, labels = ax.get_legend_handles_labels()
    order = []
    for preferred in ['TIES', 'LoRA-LEGO', 'LoraHub', 'LoRA-Soups', 'VeRA-A-Soups', 'VeRA-B-Soups', 'VeRA-Soups']:
        for i, lbl in enumerate(labels):
            if preferred in lbl and i not in order:
                order.append(i)
    for i in range(len(labels)):
        if i not in order:
            order.append(i)
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              frameon=True,
              fontsize=12,
              loc='best',
              handlelength=0.75,    # shorten the drawn line/handle
              handletextpad=0.3,   # reduce distance between handle and text
              labelspacing=0.2,    # reduce vertical space between entries
              borderpad=0.1,       # padding between legend and axes
              columnspacing=0.5
              )
    # add task type to plot to upper left
    ax.text(0.99, 0.99, task_type.upper(), transform=ax.transAxes, fontsize=14, fontweight='bold', va='top', ha='right')

    out_pdf = output_dir / f'pool_quality_lines_{task_type}.pdf'
    fig.savefig(out_pdf, dpi=300)
    plt.close(fig)
    print(f"[INFO] Saved line plot to {out_pdf}")


if __name__ == "__main__":
    for task in task_types:
        print(f"\n--- Processing {task.upper()} ---")
        df_task = process_task_data(task)
        if df_task is None or df_task.empty:
            print(f"[WARN] No data for {task}; skipping.")
            continue
        plot_line_only(task, df_task)
