import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from cycler import cycler
import math

# ---------------- CONFIG ----------------
CSV_PATH = "./experiments/csvs/result/result_ablation.csv"
OUT_DIR = Path("experiments/plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGG_CSV = OUT_DIR / "result_ablation_aggregated_relative.csv"
LATEX_PATH = OUT_DIR / "result_ablation_table_relative.tex"
PLOT_PATH = OUT_DIR / "number_tasks.pdf"

SHOW_STD = False
FULL_TABLE = False
PRECISION = 3

BASELINES = {
    "mrpc": 0.8039215686,
    "qnli": 0.4946000366099213,
    "rte": 0.7292418773,
    "sst2": 0.9094036697,
    "mnli": 0.818848701,
    "boolq": 0.8125382263
}

TASK_COLUMNS = list(BASELINES.keys())

# ---------------- Helpers ----------------


def fmt_mean_std(mean, std, prec=3):
    if pd.isna(mean):
        return "-"
    if std == 0.0 or pd.isna(std):
        return f"{mean:.{prec}f}"
    return f"{mean:.{prec}f} ({std:.{prec}f})"


def try_numeric_sort(values):
    try:
        numeric = pd.to_numeric(list(values), errors="raise")
        order = np.argsort(numeric)
        sorted_vals = [values[i] for i in order]
        return sorted_vals, True
    except Exception:
        sorted_vals = sorted(map(str, values))
        return sorted_vals, False


def makecell_mean_std(mean, std, prec=3, is_energy=False):
    if pd.isna(mean):
        return r"\makecell{--}"
    if is_energy:
        mean_str = f"{int(round(mean))}"
        if pd.isna(std) or std == 0.0:
            std_str = ""
        else:
            std_str = f"{int(round(std))}"
    else:
        mean_str = f"{mean:.{prec}f}"
        if pd.isna(std) or std == 0.0 or not FULL_TABLE:
            std_str = ""
        else:
            std_str = f"{std:.{prec}f}"

    if std_str:
        return r"\makecell{" + mean_str + r" (" + std_str + r")}"
    else:
        return r"\makecell{" + mean_str + r"}"


# ---------------- Load CSV ----------------
df = pd.read_csv(CSV_PATH)
print(f"Loaded '{CSV_PATH}'")

if not FULL_TABLE:
    df = df[~df["model"].str.endswith("_ng")]
    df = df[~df["model"].str.endswith("dare_ties")]
    df = df[~df["model"].str.endswith("veraA_soups")]
    df = df[~df["model"].str.endswith("veraB_soups")]

model_names = {
    "dare_linear": "DARE-Linear",
    "lego": "LoRA-LEGO",
    "linear": "Linear",
    "lora_soups": "LoRA-SOUPS",
    "vera_soups": "VeRA-SOUPS",
    "ties": "TIES",
    "lora_hub": "LoRAHub",
    "veraA_soups": "VeRA-A-SOUPS",
    "veraB_soups": "VeRA-B-SOUPS",
    "dare_ties": "DARE-TIES",
    "dare_linear_ng": "DARE-Linear-NG",
    "lego_ng": "LoRA-LEGO-NG",
    "linear_ng": "Linear-NG",
    "ties_ng": "TIES-NG",
    "dare_ties_ng": "DARE-TIES-NG",
    "ff": "FFT",
    "lora": "LoRA",
}
df["model"] = df["model"].replace(model_names)

if FULL_TABLE:
    model_order = [
        "Linear", "Linear-NG", "DARE-Linear", "DARE-Linear-NG",
        "TIES", "TIES-NG", "DARE-TIES", "DARE-TIES-NG",
        "LoRA-LEGO", "LoRA-LEGO-NG", "LoRAHub",
        "LoRA-SOUPS", "VeRA-A-SOUPS", "VeRA-B-SOUPS", "VeRA-SOUPS", "FFT", "LoRA",
    ]
else:
    model_order = [
        "Linear", "DARE-Linear", "TIES", "LoRA-LEGO",
        "LoRAHub", "LoRA-SOUPS", "VeRA-SOUPS", "FFT", "LoRA",
    ]

df["model"] = pd.Categorical(df["model"], categories=model_order, ordered=True)
df = df.sort_values(by=["subscenario", "model"], ascending=[True, True])

for col in TASK_COLUMNS:
    if col not in df.columns:
        df[col] = np.nan
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["final_energy"] = pd.to_numeric(df.get("final_energy"), errors="coerce")
df["summary"] = pd.to_numeric(df.get("summary"), errors="coerce")

# ---------------- Convert to relative numbers ----------------
rel_df = df.copy()
for task, baseline in BASELINES.items():
    if task in rel_df.columns:
        if baseline == 0:
            rel_df[task + "_rel"] = np.nan
        else:
            rel_df[task + "_rel"] = rel_df[task] / baseline
    else:
        rel_df[task + "_rel"] = np.nan

rel_columns = [t + "_rel" for t in TASK_COLUMNS]
rel_df["summary_relative"] = rel_df[rel_columns].mean(axis=1, skipna=True)

# ---------------- Aggregate by (subscenario, model) ----------------
agg = (
    rel_df
    .groupby(["subscenario", "model"], sort=True)
    .agg(
        summary_mean=("summary_relative", "mean"),
        summary_std=("summary_relative", "std"),
        final_mean=("final_energy", "mean"),
        final_std=("final_energy", "std")
    )
    .reset_index()
)

agg.to_csv(AGG_CSV, index=False)
print("Saved aggregated CSV (relative) to:", AGG_CSV)

# ---------------- Build table with 3 accuracy columns ----------------
# Extract subscenario 2 and 6 data
s2 = agg[agg["subscenario"] == 2].set_index("model")
s6 = agg[agg["subscenario"] == 6].set_index("model")

models = [m for m in model_order if m in s2.index or m in s6.index]

rows = []
for model in models:
    row = {"model": model}

    # Subscenario 2 accuracy
    v2 = s2.loc[model]["summary_mean"] if (model in s2.index and not pd.isna(s2.loc[model]["summary_mean"])) else np.nan
    std2 = s2.loc[model]["summary_std"] if (model in s2.index and not pd.isna(s2.loc[model]["summary_std"])) else np.nan
    row["acc_2_mean"] = v2
    row["acc_2_std"] = std2

    # Subscenario 6 accuracy
    v6 = s6.loc[model]["summary_mean"] if (model in s6.index and not pd.isna(s6.loc[model]["summary_mean"])) else np.nan
    std6 = s6.loc[model]["summary_std"] if (model in s6.index and not pd.isna(s6.loc[model]["summary_std"])) else np.nan
    row["acc_6_mean"] = v6
    row["acc_6_std"] = std6

    # Difference
    row["acc_diff_mean"] = v6 - v2 if (not pd.isna(v6) and not pd.isna(v2)) else np.nan
    if not pd.isna(std6) and not pd.isna(std2):
        row["acc_diff_std"] = math.sqrt(float(std6) ** 2 + float(std2) ** 2)
    else:
        row["acc_diff_std"] = np.nan

    # Energy (keep existing logic)
    f6 = s6.loc[model]["final_mean"] if (model in s6.index and not pd.isna(s6.loc[model]["final_mean"])) else np.nan
    f2 = s2.loc[model]["final_mean"] if (model in s2.index and not pd.isna(s2.loc[model]["final_mean"])) else np.nan
    row["final_mean"] = f6 - f2 if (not pd.isna(f6) and not pd.isna(f2)) else np.nan

    fs6 = s6.loc[model]["final_std"] if (model in s6.index and not pd.isna(s6.loc[model]["final_std"])) else np.nan
    fs2 = s2.loc[model]["final_std"] if (model in s2.index and not pd.isna(s2.loc[model]["final_std"])) else np.nan
    if not pd.isna(fs6) and not pd.isna(fs2):
        row["final_std"] = math.sqrt(float(fs6) ** 2 + float(fs2) ** 2)
    else:
        row["final_std"] = np.nan

    rows.append(row)

agg_table = pd.DataFrame(rows)

# ---------------- Build LaTeX ----------------
latex_lines = []
latex_lines.append(r"\begin{table}[ht]")
latex_lines.append(r"\centering")
latex_lines.append(r"\caption{Aggregated relative results (mean (std)) per model.}")
latex_lines.append(r"\begin{tabular}{lcccc}")
latex_lines.append(r"\toprule")
latex_lines.append(r"Method & \makecell{Avg. Accuracy\\Merging 2 Tasks} & \makecell{Avg. Accuracy\\Merging 6 Tasks} & \makecell{Difference\\(6-2)} & Energy (Joule) \\")
latex_lines.append(r"\midrule")

if not agg_table.empty:
    for _, row in agg_table.iterrows():
        model = str(row["model"]).replace("_", r"\_")

        # Column 1: Accuracy for 2 tasks
        acc_2_cell = makecell_mean_std(row["acc_2_mean"], row["acc_2_std"], prec=PRECISION)

        # Column 2: Accuracy for 6 tasks
        acc_6_cell = makecell_mean_std(row["acc_6_mean"], row["acc_6_std"], prec=PRECISION)

        # Column 3: Difference
        diff_cell = makecell_mean_std(row["acc_diff_mean"], row["acc_diff_std"], prec=PRECISION)

        # Column 4: Energy
        f_mean = row.get("final_mean", np.nan)
        if pd.isna(f_mean):
            f_mean_str = ""
        else:
            f_mean_str = f"{int(round(f_mean))}"

        latex_lines.append(f"{model} & {acc_2_cell} & {acc_6_cell} & {diff_cell} & {f_mean_str} \\\\")

latex_lines.append(r"\bottomrule")
latex_lines.append(r"\end{tabular}")
latex_lines.append(r"\end{table}")

with open(LATEX_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(latex_lines))

print("Saved LaTeX table (relative) to:", LATEX_PATH)

# ---------------- Plotting ----------------
if not FULL_TABLE:
    COLOR_HEX = [
        "#002a3e", "#4661a3", "#60387a", "#d1529d",
        "#e64767", "#ff764a", "#ffa600",
    ]

    plt.rcParams.update({
        "figure.figsize": (8, 5),
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "lines.linewidth": 2.5,
        "lines.markersize": 7,
    })

    pivot_mean = agg.pivot(index="subscenario", columns="model", values="summary_mean")
    pivot_std = agg.pivot(index="subscenario", columns="model", values="summary_std")

    sub_values = list(pivot_mean.index)
    sorted_subs, is_numeric = try_numeric_sort(sub_values)

    pivot_mean = pivot_mean.reindex(sorted_subs)
    pivot_std = pivot_std.reindex(sorted_subs)

    x_labels = [str(s) for s in pivot_mean.index]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.grid(True)
    ax.set_prop_cycle(cycler('color', COLOR_HEX))

    for model in pivot_mean.columns:
        y = pivot_mean[model].values.astype(float)
        mask = ~np.isnan(y)
        if mask.sum() == 0:
            continue
        x = np.arange(len(x_labels))[mask]
        y_plot = y[mask]
        ax.plot(x, y_plot, marker='o', label=str(model))
        if SHOW_STD:
            std = pivot_std[model].values.astype(float)
            std_masked = std[mask]
            upper = y_plot + std_masked
            lower = y_plot - std_masked
            ax.fill_between(x, lower, upper, alpha=0.2)

    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Number of Tasks Merged")
    ax.set_ylabel("Task LoRA Relative Accuracy")
    ax.legend(title="Merging Method", ncols=2, framealpha=0.7,
              title_fontsize=12, fontsize=12,
              handlelength=0.75, handletextpad=0.3,
              labelspacing=0.2, borderpad=0.1, columnspacing=0.5)
    plt.tight_layout()

    plt.savefig(PLOT_PATH, bbox_inches="tight")
    print("Saved line plot (relative) to:", PLOT_PATH)
    plt.show()

# ---------------- Quick reporting ----------------
print("\nTop-level outputs in:", OUT_DIR.resolve())
print(" - Aggregated CSV (full):", AGG_CSV)
print(" - LaTeX table:", LATEX_PATH)
if not FULL_TABLE:
    print(" - Line plot (PDF):", PLOT_PATH)
