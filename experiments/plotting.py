import re
from pathlib import Path
from typing import List, Dict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# palette you requested
COLOR_HEX = [
    "#002a3e",
    "#60387a",
    "#e64767",
    "#ffa600",
    "#4661a3",
    "#d1529d",
    "#ff764a",
]

# user-provided mapping for nicer display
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

# --- USER CONFIG ---
FILES = ["result_nlg.csv", "result_nlu.csv", "result_qa.csv"]
# models to skip (case-sensitive). Example: ["Task FFT", "basemodel"]
FILTER_MODELS: List[str] = [
    "svd", "svd_ng", "dare_ties", "dare_ties_ng", "veraA_soups", "veraB_soups", "magnitude_prune", "magnitude_prune_ng", "cat_ng", "linear_ng", "dare_linear_ng", "lego_ng", "ties_ng"
]
# output folder
OUT_DIR = Path("plots_per_csv")
OUT_DIR.mkdir(exist_ok=True)
# -------------------


def map_method_name(model: str) -> str:
    """Map model to a display name using METHOD_NAME_MAP. Try exact then lowercase match."""
    if model is None:
        return ""
    if model in METHOD_NAME_MAP:
        return METHOD_NAME_MAP[model]
    lower = model.lower()
    if lower in METHOD_NAME_MAP:
        return METHOD_NAME_MAP[lower]
    # some models may contain spaces or dashes -> try normalized keys (replace spaces/dashes with _)
    normalized = re.sub(r"[\s\-]+", "_", lower)
    if normalized in METHOD_NAME_MAP:
        return METHOD_NAME_MAP[normalized]
    # fallback: return original model string
    return model


def read_csv_file(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, sep=None, engine="python")
    df = df.rename(columns=lambda s: s.strip() if isinstance(s, str) else s)
    df["__source_file"] = p.name
    return df


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    for c in ["model", "scenario", "subscenario"]:
        if c not in df.columns:
            df[c] = ""
    for num_col in ["summary", "summary_std", "final_energy", "final_energy_std"]:
        df[num_col] = pd.to_numeric(df.get(num_col, pd.Series(np.nan, index=df.index)), errors="coerce")
    df = df.dropna(subset=["summary", "final_energy"], how="any")
    df["summary_std"] = df["summary_std"].fillna(0.0)
    df["final_energy_std"] = df["final_energy_std"].fillna(0.0)
    df["subscenario"] = df["subscenario"].fillna("").astype(str)
    df["model"] = df["model"].fillna("").astype(str)
    df["scenario"] = df["scenario"].fillna("").astype(str)

    # add display name column
    df["model_display"] = df["model"].apply(map_method_name)
    return df


def make_color_map(categories: List[str]) -> Dict[str, str]:
    cmap = {}
    palette = COLOR_HEX
    for i, cat in enumerate(sorted(categories)):
        cmap[cat] = palette[i % len(palette)]
    return cmap


def plot_scatter_with_ellipses(df: pd.DataFrame, out_path: Path, title_prefix: str = "", filter_models: List[str] = []):
    """
    Scatter plot: final_energy (x) vs summary (y), color per subscenario, ellipse=±1 std.
    Additionally: draw horizontal baseline line(s) representing the 'basemodel' performance
    (one line per scenario found in the dataframe, if available).
    """
    df_plot = df[~df["model"].isin(filter_models)].copy()
    if df_plot.empty:
        print(f"[{title_prefix}] no rows to plot after filter; skipping scatter.")
        return

    cats = df_plot["subscenario"].unique().tolist()
    color_map = make_color_map(cats)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_title(f"{title_prefix} — Energy vs Summary")
    ax.set_xlabel("Learning Energy (J)")
    ax.set_ylabel("Accuracy")

    # Plot points and ellipses, annotate with model_display
    for sub, group in df_plot.groupby("subscenario"):
        color = color_map.get(sub, "#333333")
        x = group["final_energy"].values
        y = group["summary"].values
        xs = group["final_energy_std"].values
        ys = group["summary_std"].values
        labels = group.get("model_display", group["model"]).values

        # scatter points
        ax.scatter(x, y, label=sub, edgecolors="k", linewidths=0.4, s=60, zorder=3, facecolor=color, alpha=0.95)

        # draw ellipse for each point representing ±1 std in each axis and add model label
        for xi, yi, sdx, sdy, lbl in zip(x, y, xs, ys, labels):
            width = max(1e-6, 2.0 * float(abs(sdx)))
            height = max(1e-6, 2.0 * float(abs(sdy)))
            if width <= 1e-6 and height <= 1e-6:
                width = max(width, 0.02 * max(1.0, abs(xi)))
                height = max(height, 0.02 * max(1.0, abs(yi)))
            ell = Ellipse((xi, yi), width=width, height=height, facecolor=color, alpha=0.25, edgecolor=None, zorder=2)
            ax.add_patch(ell)
            # annotate with model_display label (small, slightly offset)
            ax.annotate(str(lbl), xy=(xi, yi), xytext=(4, 4), textcoords="offset points",
                        fontsize=7, alpha=0.9, zorder=5)

    # --- Add baseline (basemodel) horizontal lines per scenario if available ---
    # find baseline rows in the original df (do not respect filter_models here)
    baseline_rows = df[df["model"].fillna("").str.lower().str.contains("basemodel")]
    if not baseline_rows.empty:
        # aggregate baseline by scenario (mean if multiple)
        baseline_by_scenario = baseline_rows.groupby("scenario").agg({
            "summary": "mean",
            "summary_std": "max"
        }).reset_index()

        # determine x-range to draw baseline lines across
        x_min, x_max = df_plot["final_energy"].min(), df_plot["final_energy"].max()
        # add small padding so the line isn't flush to edges
        x_pad = 0.00 * (x_max - x_min) if x_max != x_min else 0.0
        line_xmin = x_min - x_pad
        line_xmax = x_max + x_pad

        # draw a horizontal dashed line + ±std band for each scenario present in the plotted data
        drawn_labels = set()
        for scen in sorted(df_plot["scenario"].unique()):
            match = baseline_by_scenario[baseline_by_scenario["scenario"] == scen]
            if match.empty:
                # no baseline for this scenario
                continue
            base_val = float(match["summary"].iloc[0])

            label = f"Base ({scen})" if scen else "Base"
            # avoid duplicate legend entries if same label already drawn
            show_label = label if label not in drawn_labels else None

            ax.hlines(y=base_val, xmin=line_xmin, xmax=line_xmax, colors="k", linestyles="--",
                      linewidth=1.2, label=show_label, zorder=1)
            # draw shaded band for ±std if std > 0 (or a tiny band if std == 0 so it's visible)
            ax.annotate(f"{label}: {base_val:.3g}", xy=(line_xmax, base_val),
                        xytext=(-5, 2), textcoords="offset points", ha="right", va="bottom",
                        fontsize=8, color="k", zorder=6)
            drawn_labels.add(label)

    # legend and grid
    ax.legend(title="subscenario", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved scatter: {out_path}")


def extract_index_from_subscenario(name: str):
    if not isinstance(name, str):
        return 0, False
    m = re.search(r"_(\d+)$", name)
    if m:
        return int(m.group(1)), True
    m2 = re.search(r"(\d+)", name)
    if m2:
        return int(m2.group(1)), True
    return 0, False


def plot_line_by_model(df: pd.DataFrame, out_path: Path, title_prefix: str = "", filter_models: List[str] = []):
    df_plot = df[~df["model"].isin(filter_models)].copy()
    if df_plot.empty:
        print(f"[{title_prefix}] no rows to plot after filter; skipping line plot.")
        return

    idxs = df_plot["subscenario"].apply(lambda s: extract_index_from_subscenario(s)[0])
    found = df_plot["subscenario"].apply(lambda s: extract_index_from_subscenario(s)[1])
    df_plot = df_plot.assign(sub_idx=idxs, sub_has_idx=found)

    df_idx = df_plot[df_plot["sub_has_idx"]].copy()
    if df_idx.empty:
        print(f"[{title_prefix}] no numeric indices found in subscenario names; falling back to alphabetical order.")
        df_plot["sub_idx"] = pd.Categorical(df_plot["subscenario"], categories=sorted(df_plot["subscenario"].unique()), ordered=True).codes
        df_to_use = df_plot
    else:
        df_to_use = df_idx

    # group by original model but display using model_display (so we preserve grouping by exact model identifier)
    unique_models = sorted(df_to_use["model"].unique())
    model_colors = {m: COLOR_HEX[i % len(COLOR_HEX)] for i, m in enumerate(unique_models)}

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_title(f"{title_prefix} — Summary vs Subscenario index")
    ax.set_xlabel("Number 'Perfect' adapters")
    ax.set_ylabel("Accuracy")

    for model in unique_models:
        subdf = df_to_use[df_to_use["model"] == model].copy()
        if subdf.empty:
            continue
        subdf = subdf.sort_values("sub_idx")
        x = subdf["sub_idx"].values
        y = subdf["summary"].values
        yerr = subdf["summary_std"].values
        color = model_colors[model]
        display_name = subdf["model_display"].iloc[0] if "model_display" in subdf.columns else model
        ax.plot(x, y, label=display_name, marker="o", linewidth=2, markersize=6, zorder=4, color=color)
        ax.fill_between(x, y - yerr, y + yerr, alpha=0.15, zorder=2, facecolor=color)

    ax.legend(title="model", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved line plot: {out_path}")


def process_file(path: Path, filter_models: List[str]):
    try:
        df_raw = read_csv_file(path)
    except Exception as e:
        print(f"Failed to read {path.name}: {e}")
        return
    df = prepare_dataframe(df_raw)
    stem = path.stem
    title_prefix = f"{path.name}"
    scatter_out = OUT_DIR / f"{stem}_scatter.png"
    line_out = OUT_DIR / f"{stem}_line.png"
    plot_scatter_with_ellipses(df, scatter_out, title_prefix=title_prefix, filter_models=filter_models)
    plot_line_by_model(df, line_out, title_prefix=title_prefix, filter_models=filter_models)


def main():
    existing = []
    for f in FILES:
        p = Path(__file__).parent / "csvs" / "result" / f
        if p.exists():
            existing.append(p)
        else:
            print(f"File not found: {p}")
    if not existing:
        print("No CSV files found among:", FILES)
        return
    print("Processing files:", [p.name for p in existing])
    for p in existing:
        process_file(p, FILTER_MODELS)


if __name__ == "__main__":
    main()
