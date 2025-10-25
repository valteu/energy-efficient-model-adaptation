import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import math
from matplotlib.patches import Ellipse

# ---------------- CONFIG ----------------
SHOW_PARETO_OPTIMAL = False
COLORS = ["#002a3e", "#60387a", "#e64767", "#ffa600"]
GREY_COLOR = "#808080"

# Which CSV files to process
CSV_FILES = ['result_nlg.csv', 'result_nlu.csv', 'result_qa.csv']
OUT_PLOTS_DIR = Path(__file__).parent / "plots"
OUT_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Methods to ignore for plotting or table generation (raw method names from CSV)
PLOT_IGNORE_METHODS = ["svd", "svd_ng", "magnitude_prune", "magnitude_prune_ng", "dare_linear"]
TABLE_IGNORE_METHODS = ["svd", "svd_ng", "magnitude_prune", "magnitude_prune_ng", "dare_linear"]

# Scenario -> dataset columns to show (exact order)
SCENARIO_DATASETS = {
    "qa": ["commonsense_qa", "logiqa", "mathqa"],
    "nlg": ["samsum", "e2e_nlg", "web_nlg"],
    "nlu": ["mrpc", "rte", "sst2"],
}

# Method ordering and display name mapping
BASELINE_ORDER = [
    "basemodel",
    "Task FFT",
    "Task LoRA",
]

OTHER_ORDER = [
    "svd", "svd_ng", "linear", "linear_ng", "cat", "cat_ng",
    "dare_linear", "dare_linear_ng", "magnitude_prune", "magnitude_prune_ng",
    "dare_ties", "dare_ties_ng", "ties", "ties_ng",
    "lego", "lego_ng", "lora_hub", "lora_soups",
    "veraA_soups", "veraB_soups", "vera_soups"
]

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
    "veraA_soups": "VeRA-A-Soups (Ours)",
    "veraB_soups": "VeRA-B-Soups (Ours)",
    "vera_soups": "VeRA-Soups (Ours)",
}

# ---------------- Helpers ----------------


def latex_escape(s: str) -> str:
    """Escape LaTeX special characters (including underscores)."""
    if s is None:
        return ""
    s = str(s)
    s = s.replace("\\", r"\textbackslash{}")
    escapes = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}"
    }
    for k, v in escapes.items():
        s = s.replace(k, v)
    return s


def map_method_display(raw_name: str, scenario_name: str):
    if pd.isna(raw_name):
        return raw_name
    rn = str(raw_name)
    if rn in METHOD_NAME_MAP:
        return METHOD_NAME_MAP[rn]
    if rn.lower() == "basemodel":
        return "Basemodel"
    if rn.lower().startswith("task fft".lower()) or rn.lower().startswith("task fft"):
        return "Task FFT"
    if rn.lower().startswith("task lora".lower()) or rn.lower().startswith("task lora"):
        return "Task LoRA"
    if rn.endswith("_ff_v1") or "_ff" in rn:
        return "Mixed FFT"
    if rn.endswith("_lora_v1") or "_lora" in rn:
        return "Mixed LoRA"
    return rn


def get_pareto_optimal(df, x_col='final_energy', y_col='summary'):
    """Find pareto optimal points (minimize x, maximize y) returns indices of df (relative)."""
    points = df[[x_col, y_col]].values
    pareto = []
    for i, point in enumerate(points):
        is_pareto = True
        for j, other in enumerate(points):
            if i == j:
                continue
            if (other[0] <= point[0]) and (other[1] >= point[1]):
                if (other[0] < point[0]) or (other[1] > point[1]):
                    is_pareto = False
                    break
        if is_pareto:
            pareto.append(i)
    return pareto

# ---------------- Plot ----------------


def create_scatter_plot(df: pd.DataFrame, scenario_name: str, output_path: Path):
    """Create scatter plot for a given scenario with error ellipses. Respects PLOT_IGNORE_METHODS."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Check if we have std columns
    has_std = 'final_energy_std' in df.columns and 'summary_std' in df.columns

    # Get unique subscenarios (excluding baseline for coloring)
    subscenarios = [s for s in df['subscenario'].unique() if s != 'baseline']
    subscenarios.sort()

    # Plot baseline points in grey and basemodel horizontal line
    baseline_df = df[df['subscenario'] == 'baseline'].copy()

    basemodel = baseline_df[baseline_df['model'] == 'basemodel']
    if not basemodel.empty:
        y_val = basemodel['summary'].values[0]
        ax.axhline(y=y_val, color=GREY_COLOR, linestyle='--', alpha=0.6, label='basemodel', zorder=1)

    # baseline models
    ff_name = f"{scenario_name}_ff_v1"
    lora_name = f"{scenario_name}_lora_v1"
    baseline_models = [ff_name, lora_name]

    # plot explicit baseline models if present
    for model in baseline_models:
        model_data = baseline_df[baseline_df['model'] == model]
        if not model_data.empty and model not in PLOT_IGNORE_METHODS:
            x_val = model_data['final_energy'].values[0]
            y_val = model_data['summary'].values[0]

            ax.scatter(x_val, y_val, color=GREY_COLOR, s=100, alpha=0.7,
                       label=model, zorder=3, edgecolors='black', linewidths=0.5)

            # Add error ellipse if std available
            if has_std:
                x_std = model_data['final_energy_std'].values[0]
                y_std = model_data['summary_std'].values[0]
                if not pd.isna(x_std) and not pd.isna(y_std) and x_std > 0 and y_std > 0:
                    ellipse = Ellipse((x_val, y_val), width=2 * x_std, height=2 * y_std,
                                      facecolor=GREY_COLOR, alpha=0.2, edgecolor=GREY_COLOR,
                                      linewidth=1, zorder=2)
                    ax.add_patch(ellipse)

    # plot other baseline rows (Task LoRA / FFT etc.)
    other_baseline = baseline_df[~baseline_df['model'].isin(['basemodel', ff_name, lora_name])]
    for idx, row in other_baseline.iterrows():
        if row['model'] in PLOT_IGNORE_METHODS:
            continue
        x_val = row['final_energy']
        y_val = row['summary']

        ax.scatter(x_val, y_val, color=GREY_COLOR, s=90, alpha=0.6,
                   label="", zorder=2, edgecolors='black', linewidths=0.4)

        # Add error ellipse if std available
        if has_std:
            x_std = row.get('final_energy_std', 0)
            y_std = row.get('summary_std', 0)
            if not pd.isna(x_std) and not pd.isna(y_std) and x_std > 0 and y_std > 0:
                ellipse = Ellipse((x_val, y_val), width=2 * x_std, height=2 * y_std,
                                  facecolor=GREY_COLOR, alpha=0.2, edgecolor=GREY_COLOR,
                                  linewidth=1, zorder=1)
                ax.add_patch(ellipse)

    # Plot non-baseline points with colors per subscenario
    for i, subscenario in enumerate(subscenarios):
        sub_df = df[(df['subscenario'] == subscenario) & (~df['model'].isin(PLOT_IGNORE_METHODS))]
        color = COLORS[i % len(COLORS)]
        first_for_label = True

        for _, row in sub_df.iterrows():
            x_val = row['final_energy']
            y_val = row['summary']

            label = subscenario if first_for_label else ""
            ax.scatter(x_val, y_val, color=color, s=100, alpha=0.85,
                       label=label, zorder=4, edgecolors='black', linewidths=0.5)

            # Add error ellipse if std available
            if has_std:
                x_std = row.get('final_energy_std', 0)
                y_std = row.get('summary_std', 0)
                if not pd.isna(x_std) and not pd.isna(y_std) and x_std > 0 and y_std > 0:
                    ellipse = Ellipse((x_val, y_val), width=2 * x_std, height=2 * y_std,
                                      facecolor=color, alpha=0.15, edgecolor=color,
                                      linewidth=1, zorder=3)
                    ax.add_patch(ellipse)

            # annotate model label
            ax.annotate(row['model'],
                        (x_val, y_val),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=7, alpha=0.7)
            first_for_label = False

    # Pareto line
    if SHOW_PARETO_OPTIMAL:
        non_baseline_df = df[df['subscenario'] != 'baseline'].reset_index(drop=True)
        if not non_baseline_df.empty:
            pareto_indices = get_pareto_optimal(non_baseline_df)
            pareto_df = non_baseline_df.iloc[pareto_indices].sort_values('final_energy')
            if len(pareto_df) > 1:
                ax.plot(pareto_df['final_energy'], pareto_df['summary'],
                        linestyle='--', linewidth=2, alpha=0.6, color='k', label='Pareto Optimal', zorder=5)

    ax.set_xlabel('Final Energy', fontsize=12)
    ax.set_ylabel('Summary (Avg. Accuracy)', fontsize=12)
    ax.set_title(f'{scenario_name.upper()} - Energy vs Performance', fontsize=14)
    ax.grid(True, alpha=0.3)

    # Build legend removing duplicate labels
    handles, labels = ax.get_legend_handles_labels()
    by_label = {}
    for h, l in zip(handles, labels):
        if l and l not in by_label:
            by_label[l] = h
    ax.legend(by_label.values(), by_label.keys(), loc='best', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved plot: {output_path}")

# ---------------- LaTeX Table ----------------


def format_value_with_std(mean_val, std_val, is_energy=False):
    """Format a value as 'mean (std)' or just 'mean' if std is not available."""
    if mean_val is None or (isinstance(mean_val, float) and math.isnan(mean_val)):
        return "-"

    mean_str = f"{mean_val:.2f}" if not is_energy else f"{mean_val:.0f}"

    if std_val is None or (isinstance(std_val, float) and (math.isnan(std_val) or std_val == 0)):
        return mean_str

    std_str = f"{std_val:.2f}" if not is_energy else f"{std_val:.0f}"
    return f"{mean_str} ({std_str})"


def create_latex_table(df: pd.DataFrame, scenario_name: str, output_path: Path):
    """
    Create LaTeX table for a given scenario with mean (std) formatting.
    Uses SCENARIO_DATASETS to select exactly 3 dataset columns.
    Respects TABLE_IGNORE_METHODS. Bold best values per subscenario per column.
    """
    # Determine task columns for this scenario
    scenario_key = scenario_name.lower()
    if scenario_key not in SCENARIO_DATASETS:
        raise ValueError(f"Unknown scenario '{scenario_name}'. Add it to SCENARIO_DATASETS.")
    task_cols = SCENARIO_DATASETS[scenario_key]

    # Check if we have std columns
    has_std = all(f'{col}_std' in df.columns for col in ['final_energy', 'summary'] + task_cols)

    # Column spec: Method | Energy | Avg. Accuracy | ds1 | ds2 | ds3
    num_cols = 3 + len(task_cols)
    col_spec = 'l' + 'r' * (num_cols - 1)

    # Subscenarios order: baseline first if present, then sorted
    subs_present = list(df['subscenario'].unique())
    subscenarios = []
    if 'baseline' in subs_present:
        subscenarios.append('baseline')
    for s in sorted(set(subs_present) - {'baseline'}):
        subscenarios.append(s)

    latex = []
    latex.append("\\begin{table}[h]")
    latex.append("\\centering")
    latex.append("\\fontsize{8.5}{5}\\selectfont")
    latex.append(f"\\begin{{tabular}}{{{col_spec}}}")
    latex.append("\\toprule")

    # Header
    header_cells = ["Method", "Learning Energy (J)", "Avg. Accuracy"] + [c.replace('_', ' ').upper() for c in task_cols]
    latex.append(" & ".join(header_cells) + " \\\\")
    latex.append("\\midrule")

    # For each subscenario block, compute best values per column for bolding (based on mean only)
    for subscenario in subscenarios:
        subscenario_label = "Number of Perfect Adapters: " + subscenario[-1] if subscenario[-1].isdigit() else subscenario.capitalize()
        latex.append(f"\\multicolumn{{{num_cols}}}{{c}}{{{latex_escape(subscenario_label)}}} \\\\")
        latex.append("\\midrule")

        sub_df = df[df['subscenario'] == subscenario]
        if sub_df.empty:
            latex.append("\\multicolumn{" + str(num_cols) + "}{c}{(no rows)} \\\\")
            latex.append("\\midrule")
            continue

        # Prepare filtered rows (skip methods in TABLE_IGNORE_METHODS)
        rows = sub_df[~sub_df['model'].isin(TABLE_IGNORE_METHODS)].copy()

        def safe_float_series(s):
            return pd.to_numeric(s, errors='coerce')

        energy_vals = safe_float_series(rows['final_energy'])
        summary_vals = safe_float_series(rows['summary'])

        best_energy = None
        if not energy_vals.dropna().empty:
            best_energy = energy_vals.min()

        best_summary = None
        if not summary_vals.dropna().empty:
            best_summary = summary_vals.max()

        best_tasks = {}
        for t in task_cols:
            if t in rows.columns:
                vals = safe_float_series(rows[t])
                if not vals.dropna().empty:
                    best_tasks[t] = vals.max()
                else:
                    best_tasks[t] = None
            else:
                best_tasks[t] = None

        def ordering_key(method_name):
            if method_name in TABLE_IGNORE_METHODS:
                return (9999, method_name)
            low = str(method_name).lower()
            if low == "basemodel":
                return (0, 0)
            if low.startswith("task fft") or low == "task fft":
                return (0, 1)
            if low.startswith("task lora") or low == "task lora":
                return (0, 2)
            if f"{scenario_name}_ff_v1" in method_name or "_ff_v1" in low or "_ff" in low:
                return (0, 3)
            if f"{scenario_name}_lora_v1" in method_name or "_lora_v1" in low or "_lora" in low:
                return (0, 4)
            if method_name in OTHER_ORDER:
                return (1, OTHER_ORDER.index(method_name))
            if low in OTHER_ORDER:
                return (1, OTHER_ORDER.index(low))
            return (2, method_name.lower())

        rows_sorted = rows.sort_values('model', key=lambda s: s.map(lambda x: (ordering_key(x), x)))

        # For each row, format cells with mean (std)
        for _, r in rows_sorted.iterrows():
            method_raw = str(r['model'])
            if method_raw in TABLE_IGNORE_METHODS:
                continue

            display_name = map_method_display(method_raw, scenario_name)
            display_name_escaped = latex_escape(display_name)

            cells = []
            cells.append(display_name_escaped)

            # Energy cell
            energy_val = None
            energy_std = None
            try:
                energy_val = float(r['final_energy']) if not pd.isna(r['final_energy']) else None
                if has_std:
                    energy_std = float(r['final_energy_std']) if not pd.isna(r['final_energy_std']) else None
            except Exception:
                pass

            energy_str = format_value_with_std(energy_val, energy_std if has_std else None, is_energy=True)
            if energy_str != "-" and best_energy is not None and energy_val is not None:
                if np.isclose(energy_val, float(best_energy), atol=1e-9):
                    energy_str = "\\textbf{" + energy_str + "}"
            cells.append(energy_str)

            # Summary cell
            summary_val = None
            summary_std = None
            try:
                summary_val = float(r['summary']) if not pd.isna(r['summary']) else None
                if has_std:
                    summary_std = float(r['summary_std']) if not pd.isna(r['summary_std']) else None
            except Exception:
                pass

            summary_str = format_value_with_std(summary_val, summary_std if has_std else None)
            if summary_str != "-" and best_summary is not None and summary_val is not None:
                if np.isclose(summary_val, float(best_summary), atol=1e-9):
                    summary_str = "\\textbf{" + summary_str + "}"
            cells.append(summary_str)

            # Task columns
            for t in task_cols:
                task_val = None
                task_std = None
                if t in r.index:
                    try:
                        task_val = float(r[t]) if not pd.isna(r[t]) else None
                        if has_std and f'{t}_std' in r.index:
                            task_std = float(r[f'{t}_std']) if not pd.isna(r[f'{t}_std']) else None
                    except Exception:
                        pass

                task_str = format_value_with_std(task_val, task_std if has_std else None)
                best = best_tasks.get(t, None)
                if task_str != "-" and best is not None and task_val is not None:
                    if np.isclose(task_val, float(best), atol=1e-9):
                        task_str = "\\textbf{" + task_str + "}"

                cells.append(task_str)

            latex.append(" & ".join(cells) + " \\\\")

        latex.append("\\midrule")

    latex.append("\\bottomrule")
    latex.append("\\end{tabular}")
    latex.append(f"\\caption{{{latex_escape(scenario_name.upper())} Results}}")
    latex.append(f"\\label{{tab:{latex_escape(scenario_name)}}}")
    latex.append("\\end{table}")

    # Write to file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(latex))

    print(f"Saved LaTeX table: {output_path}")

# ---------------- Main ----------------


def main():
    this_dir = Path(__file__).parent
    csv_dir = this_dir / "csvs" / "result"
    if not csv_dir.exists():
        print(f"Error: {csv_dir} not found. Place CSV files there and re-run.")
        return

    for csv_file_name in CSV_FILES:
        csv_path = csv_dir / csv_file_name
        if not csv_path.exists():
            print(f"Warning: {csv_path} not found, skipping...")
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception:
            try:
                df = pd.read_csv(csv_path, delim_whitespace=True)
            except Exception as e:
                print(f"Failed to read {csv_path}: {e}")
                continue

        scenario_name = csv_file_name.replace('result_', '').replace('.csv', '')
        print(f"\nProcessing {csv_path} -> scenario: {scenario_name}")

        # set energy of task LoRA/FFT to NaN always
        df.loc[df['model'].str.lower().str.contains('task fft', na=False), 'final_energy'] = np.nan
        df.loc[df['model'].str.lower().str.contains('task lora', na=False), 'final_energy'] = np.nan
        if 'final_energy_std' in df.columns:
            df.loc[df['model'].str.lower().str.contains('task fft', na=False), 'final_energy_std'] = np.nan
            df.loc[df['model'].str.lower().str.contains('task lora', na=False), 'final_energy_std'] = np.nan

        plot_output = OUT_PLOTS_DIR / f'plot_{scenario_name}.pdf'
        try:
            create_scatter_plot(df, scenario_name, plot_output)
        except Exception as e:
            print(f"Plot generation failed for {scenario_name}: {e}")

        table_output = OUT_PLOTS_DIR / f'table_{scenario_name}.tex'
        try:
            create_latex_table(df, scenario_name, table_output)
        except Exception as e:
            print(f"LaTeX table generation failed for {scenario_name}: {e}")

    print("\n✓ All files processed successfully!")


if __name__ == "__main__":
    main()
