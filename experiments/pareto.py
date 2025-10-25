import math
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from matplotlib.lines import Line2D

# ensure adjustText is available
try:
    from adjustText import adjust_text
except Exception as e:
    raise ImportError("Please install adjustText (pip install adjustText) to run this script.") from e

# NUMBER_PERFECT_ADAPTERS = 3
FONRT_SIZE = 14

COLOR_HEX = [
    "#002a3e",  # 0: linear / cat group
    "#4661a3",  # 1: SVD
    "#60387a",  # 2: heuristics (DARE / Magnitude / etc)
    "#d1529d",  # 3: NG / LoraHub
    "#e64767",  # 4: SVD-NG special
    "#ff764a",  # 5: soups (LoRA-Soups)
    "#ffa600",  # 6: fallback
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
    "veraA_soups": "VeRA-A-Soups",
    "veraB_soups": "VeRA-B-Soups",
    "vera_soups": "VeRA-Soups",
    "nlg_ff_v1": "Mixed FFT",
    "nlg_lora_v1": "Mixed LoRA",
    "qa_ff_v1": "Mixed FFT",
    "qa_lora_v1": "Mixed LoRA",
    "nlu_ff_v1": "Mixed FFT",
    "nlu_lora_v1": "Mixed LoRA",
}


def get_method_display(model_key):
    return METHOD_NAME_MAP.get(model_key, model_key)


def get_method_group(display_name):
    if display_name in ["basemodel", "Base Model", "Task FFT", "Task LoRA", "Mixed FFT", "Mixed LoRA"]:
        return "baseline"
    if display_name in ["Linear", "CAT"]:
        return "baseline_methods"
    if display_name == "SVD":
        return "svd"
    if any(x in display_name for x in ["DARE-Linear", "DARE-TIES", "Magnitude-Prune", "TIES", "LoRA-LEGO"]) and "-NG" not in display_name:
        return "heur"
    if ("-NG" in display_name) or display_name == "LoraHub" or "LoraHub" in display_name:
        return "opt"
    if "Soups" in display_name or "soups" in display_name.lower() or "VeRA" in display_name:
        return "gd"
    return "other"


def get_method_color_by_group(display_name):
    g = get_method_group(display_name)
    if g == "baseline_methods":
        return COLOR_HEX[0]
    if g == "heur":
        return COLOR_HEX[1]
    if g == "opt":
        return COLOR_HEX[2]
    if g == "gd":
        return COLOR_HEX[3]
    return '#000000'


def is_pareto_optimal(points):
    is_optimal = np.ones(len(points), dtype=bool)
    for i, (x_i, y_i) in enumerate(points):
        for j, (x_j, y_j) in enumerate(points):
            if i != j:
                if x_j < x_i and y_j > y_i:
                    is_optimal[i] = False
                    break
    return is_optimal


def offset_in_data_coords(ax, x, y, offset_pixels=6, angle_deg=45):
    """
    Return (x_off, y_off) in data coordinates that correspond to shifting the display (pixel) coordinates
    of point (x,y) by offset_pixels along angle_deg.
    Small default offset (6 px) so labels start very close to points.
    Default angle 45 degrees -> bottom-right in display coords.
    """
    angle_rad = math.radians(angle_deg)
    ux = math.cos(angle_rad)
    uy = math.sin(angle_rad)
    disp = ax.transData.transform((x, y))
    disp_label = (disp[0] + ux * offset_pixels, disp[1] + uy * offset_pixels)
    data_label = ax.transData.inverted().transform(disp_label)
    return data_label[0], data_label[1]


def plot_scenario(df, scenario_type, ax, show_all_labels=True):
    final_subscenario = f"{scenario_type}_{NUMBER_PERFECT_ADAPTERS}"

    filtered = df[
        (df['subscenario'] == 'baseline') |
        (df['subscenario'] == final_subscenario)
    ].copy()

    filtered['method_display'] = filtered['model'].map(METHOD_NAME_MAP).fillna(filtered['model'])

    if 'final_energy' in filtered.columns:
        filtered['final_energy_kJ'] = filtered['final_energy'] / 1000.0
    elif 'final_energy_kJ' not in filtered.columns:
        filtered['final_energy_kJ'] = np.nan

    baselines = filtered[filtered['subscenario'] == 'baseline'].copy()
    plot_data = filtered[filtered['subscenario'] != 'baseline'].copy()

    points_df = plot_data[['final_energy_kJ', 'summary']].dropna()
    points = points_df.values
    indices = points_df.index

    plot_data['is_pareto'] = False
    if len(points) > 0:
        pareto_mask = is_pareto_optimal(points)
        plot_data.loc[indices, 'is_pareto'] = pareto_mask

    all_x = pd.concat([plot_data['final_energy_kJ'].dropna(), baselines['final_energy_kJ'].dropna()])
    if len(all_x) > 0:
        x_min, x_max = all_x.min(), all_x.max()
        x_range = max(x_max - x_min, 1e-6)
    else:
        x_range = 1.0

    baseline_plotted = False
    for _, row in baselines.iterrows():
        x = row.get('final_energy_kJ')
        y = row.get('summary')
        if pd.isna(x) or pd.isna(y):
            continue
        display = row['method_display']
        color = get_method_color_by_group(display)
        ax.scatter(x, y, color=color, s=140, marker='D', zorder=0, edgecolors='black', linewidths=0.6, alpha=0.9)
        baseline_plotted = True

    for _, row in plot_data.iterrows():
        x = row.get('final_energy_kJ')
        y = row.get('summary')
        if pd.isna(x) or pd.isna(y):
            continue
        display = row['method_display']
        color = get_method_color_by_group(display)
        if row['is_pareto']:
            ax.scatter(x, y, color=color, s=120, zorder=2, edgecolors='black', linewidths=0.6)
        else:
            ax.scatter(x, y, color=color, alpha=0.5, s=45, zorder=1, edgecolors='black', linewidths=0.2)

    # create label Text objects very close to each point, with rotation=0 (always horizontal)
    texts = []
    anchor_xs = []
    anchor_ys = []

    # Baseline labels (show with value) -- skip Task FFT and Task LoRA here (we handle them later, left of line)
    for _, row in baselines.iterrows():
        x = row.get('final_energy_kJ')
        y = row.get('summary')
        if pd.isna(x) or pd.isna(y):
            continue
        display = row['method_display']
        try:
            if display.lower() == "basemodel":
                display = "Base Model"
            summary_txt = f"{display}"
        except Exception:
            summary_txt = f"{display}"
        lx, ly = offset_in_data_coords(ax, x, y, offset_pixels=6, angle_deg=45)  # bottom-right default
        t = ax.text(lx, ly, summary_txt, fontsize=FONRT_SIZE, fontweight='bold', rotation=0, ha='left', va='center', zorder=5)
        texts.append(t)
        anchor_xs.append(x)
        anchor_ys.append(y)

    # baseline horizontal lines and special left-side labels for Task FFT and Task LoRA
    # collect y-values for deciding which is upper/lower
    task_vals = {}
    for baseline_key in ['basemodel', 'Task LoRA']:
        row_candidates = baselines[(baselines['model'] == baseline_key) | (baselines['method_display'] == baseline_key)]
        if not row_candidates.empty:
            y_val = row_candidates['summary'].iloc[0]
            if pd.isna(y_val):
                continue
            linestyle = '-'
            if 'LoRA' in baseline_key:
                linestyle = '--'
            ax.axhline(y=y_val, color='black', linestyle=linestyle, linewidth=1, alpha=0.6, zorder=-1)
            display_name = row_candidates['method_display'].iloc[0]

            if baseline_key in ['Task LoRA']:
                task_vals[baseline_key] = float(y_val)
                continue  # label placed after we know both y-values (to determine top/bottom)
    if task_vals:
        left_x = ax.get_xlim()[0]
        # small inner padding so the label is inside the axes area
        x_padding = 0.01 * x_range
        # if both available, decide which is upper/lower
        if 'Task LoRA' in task_vals:
            lora_y = task_vals['Task LoRA']
            ax.text(left_x + x_padding, lora_y, f"Task LoRA = {lora_y:.2f}", fontsize=FONRT_SIZE, ha='left', va='bottom', fontweight='bold', zorder=6)
        else:
            # only one present -> place it with reasonable vertical alignment (center)
            for k, y_val in task_vals.items():
                ax.text(left_x + x_padding, y_val, f"{k} = {y_val:.2f}", fontsize=FONRT_SIZE, ha='left', va='center', fontweight='bold', zorder=6)

    # Non-pareto labels (if requested) and pareto labels
    non_pareto = plot_data[plot_data['is_pareto'] == False]
    if len(non_pareto) > 0 and show_all_labels:
        for _, row in non_pareto.iterrows():
            x = row['final_energy_kJ']
            y = row['summary']
            display = row['method_display']
            lx, ly = offset_in_data_coords(ax, x, y, offset_pixels=6, angle_deg=45)
            t = ax.text(lx, ly, f"{display}", fontsize=FONRT_SIZE, rotation=0, ha='left', va='center', zorder=5)
            texts.append(t)
            anchor_xs.append(x)
            anchor_ys.append(y)

    pareto = plot_data[plot_data['is_pareto'] == True]
    if len(pareto) > 0:
        for _, row in pareto.iterrows():
            x = row['final_energy_kJ']
            y = row['summary']
            display = row['method_display']
            lx, ly = offset_in_data_coords(ax, x, y, offset_pixels=6, angle_deg=45)
            t = ax.text(lx, ly, f"{display}", fontsize=FONRT_SIZE, rotation=0, ha='left', va='center', zorder=6)
            texts.append(t)
            anchor_xs.append(x)
            anchor_ys.append(y)

    if texts:
        adjust_text(
            texts,
            x=anchor_xs,
            y=anchor_ys,
            ax=ax,
            only_move={'points': 'none', 'text': 'xy'},  # allow text to move anywhere; points stay
            expand_text=(1.01, 1.01),
            expand_points=(1.00, 1.00),
            force_text=0.08,
            force_points=0.08,
            precision=0.1,
            lim=200,  # iteration limit
        )

    # legend & labels (unchanged)
    present_display_names = pd.concat([filtered['method_display']]).unique().tolist()
    group_to_repr = {
        r'$\mathcal{M}_{baseline}$': ("baseline_methods", COLOR_HEX[0]),
        r'$\mathcal{M}_{heur}$': ("heur", COLOR_HEX[1]),
        r'$\mathcal{M}_{opt}$': ("opt", COLOR_HEX[2]),
        r'$\mathcal{M}_{gd}$': ("gd", COLOR_HEX[3]),
        r'Other': ("other", COLOR_HEX[4]),
    }

    legend_handles = []
    legend_labels = []
    present_groups = set(get_method_group(name) for name in present_display_names)
    for label, (grp_key, color) in group_to_repr.items():
        if grp_key in present_groups:
            handle = Line2D([0], [0], marker='o', color='w',
                            markeredgecolor='black', markerfacecolor=color, markersize=8)
            legend_handles.append(handle)
            legend_labels.append(label)

    extra_handles = []
    extra_labels = []
    if baseline_plotted:
        extra_handles.append(Line2D([0], [0], marker='D', color='w', markeredgecolor='black', markerfacecolor='black', markersize=8))
        extra_labels.append('Baselines')

    if legend_handles or extra_handles:
        handles = legend_handles + extra_handles
        labels = legend_labels + extra_labels
        # ax.legend(handles, labels, loc='best', fontsize=13.5, frameon=False)
        ax.legend(handles, labels,
                  loc='best',
                  fontsize=FONRT_SIZE,
                  handlelength=1.0,    # shorten the drawn line/handle
                  handletextpad=0.3,   # reduce distance between handle and text
                  labelspacing=0.2,    # reduce vertical space between entries
                  borderpad=0.2,       # padding between legend and axes
                  columnspacing=0.6)

    ax.set_xlabel('GPU Energy Consumption (kJ)', fontsize=FONRT_SIZE)
    ax.set_ylabel('ROUGE-L F1 score' if scenario_type.upper() == "NLG" else 'Accuracy', fontsize=FONRT_SIZE)
    # set ticks font size
    ax.tick_params(axis='both', labelsize=FONRT_SIZE)
    print(scenario_type, ax.get_xlim(), ax.get_ylim())
    ax.text(0, 0.0, scenario_type.upper(), transform=plt.gcf().transFigure, fontsize=FONRT_SIZE, fontweight='bold')

    # ax.set_title(f"{scenario_type.upper()} Task Performance With {NUMBER_PERFECT_ADAPTERS} of 3 'Perfect' Adapters", fontsize=13.5, fontweight='bold')
    ax.grid(True, alpha=0.3)
    left, right = ax.get_xlim()
    ax.set_xlim(left, right + 0.12 * x_range)


if __name__ == "__main__":
    for NUMBER_PERFECT_ADAPTERS in [0, 1, 2, 3]:
        data_dir = Path('experiments/csvs/result')
        files = {
            'qa': data_dir / 'result_qa.csv',
            'nlg': data_dir / 'result_nlg.csv',
            'nlu': data_dir / 'result_nlu.csv'
        }

        SHOW_ALL_LABELS = False

        for scenario, filepath in files.items():
            try:
                df = pd.read_csv(filepath, sep=None, engine='python')
                print(f"Loaded {scenario}: {len(df)} rows, {len(df.columns)} columns")
                fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
                plot_scenario(df, scenario, ax, show_all_labels=SHOW_ALL_LABELS)
                outname = f'experiments/plots/pool/energy_performance_{scenario}_perfect_adatpers_{NUMBER_PERFECT_ADAPTERS}.pdf'
                plt.tight_layout()
                fig.savefig(outname, dpi=300, bbox_inches='tight')
                print(f"Saved: {outname}")
                # plt.show()
                plt.close(fig)
            except FileNotFoundError:
                print(f"Warning: {filepath} not found")
            except Exception as e:
                print(f"Error loading {scenario}: {e}")

        print("Done.")
