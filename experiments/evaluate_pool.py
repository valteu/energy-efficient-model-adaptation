from pathlib import Path
import numpy as np
import pandas as pd
import torch
import plotly.graph_objects as go
from typing import List, Any, Tuple, Optional
from transformers import AutoModelForCausalLM

from tp_helper import ModelConfig, get_dataset, fix_permissions, get_adapters_path
from evaluation import (
    evaluate_by_rouge,
    evaluate_by_multiple_choice,
    evaluate_by_perplexity,
)

# ------------------------------
# CONFIG: list your datasets & adapters here
# ------------------------------
DATASETS = [
    "nlg_web_nlg",
    "nlg_e2e_nlg",
    "nlg_samsum"
]

ADAPTERS = [
    None,
    "nlu_civil_comments_sexuallyexplicit_lora_v1",
    "nlu_civil_comments_insult_lora_v1",
    "nlu_civil_comments_threat_lora_v1",
    "nlu_civil_comments_severtoxicity_lora_v1",
    "nlu_civil_comments_toxicity_lora_v1",
    "nlu_civil_comments_obscenity_lora_v1",
    "nlu_sentiment140_lora_v1",
    "nlu_imdb_lora_v1",
    "nlu_yelp_polarity_lora_v1",
    "qa_mctaco_answer_generation_transient_stationary_lora_v1",
    "nlg_gigaword_summarization_lora_v1",
    "nlg_rocstories_title_answer_generation_lora_v1",
    "nlg_scruples_anecdotes_title_generation_lora_v1",
    "qa_cosmoqa_answer_generation_lora_v1",
    "qa_quoref_answer_generation_lora_v1",
    "nlg_samsum_ff_v1",
    "nlg_samsum_lora_v1",
    "nlg_e2e_nlg_ff_v1",
    "nlg_e2e_nlg_lora_v1",
    "nlg_web_nlg_ff_v1",
    "nlg_web_nlg_lora_v1",
    "qa_dflt_mmlu_other_lora_v1",
    "qa_dflt_mmlu_social_sciences_lora_v1",
    "qa_dflt_mmlu_stem_lora_v1",
    "qa_dflt_mmlu_humanities_lora_v1",
    "nlu_cola_lora_v1",
    "nlu_mrpc_lora_v1",
    "nlu_rte_lora_v1",
    "nlu_sst2_lora_v1",
]

# Define which adapters should only be evaluated on their primary dataset
PRIMARY_DATASET_ONLY_ADAPTERS = {
    # "qa_mmlu_all_lora_v1": "qa_mmlu_all",
    # "qa_mmlu_all_ff_v1": "qa_mmlu_all",
    # "nlg_e2e_nlg_ff_v1": "nlg_e2e_nlg",
    # "nlg_e2e_nlg_lora_v1": "nlg_e2e_nlg",
    # "nlg_samsum_ff_v1": "nlg_samsum",
    # "nlg_samsum_lora_v1": "nlg_samsum",
    # "nlg_web_nlg_ff_v1": "nlg_web_nlg",
    # "nlg_web_nlg_lora_v1": "nlg_web_nlg",
}

OUT_DIR = Path(__file__).parent
CSV_PATH = OUT_DIR / "evaluation_results_iid.csv"
PERP_CSV_PATH = OUT_DIR / "evaluation_perplexity_results_iid.csv"
HTML_PATH = OUT_DIR / "evaluation_matrix_colored_iid.html"

EVALUATION_MAPPING = {
    "qa": "rouge",
    "nlu": "mc",
    "nlg": "rouge"
}


def pick_eval_method(dataset_name: str) -> str:
    prefix = dataset_name.split("_")[0]
    return EVALUATION_MAPPING.get(prefix, "rouge")


def get_datasets_for_adapter(adapter: Optional[str], all_datasets: List[str]) -> List[str]:
    """
    Return the list of datasets to evaluate for a given adapter.
    If the adapter is in PRIMARY_DATASET_ONLY_ADAPTERS, return only its primary dataset.
    Otherwise, return all datasets.
    """
    if adapter is None:
        return all_datasets

    if adapter in PRIMARY_DATASET_ONLY_ADAPTERS:
        primary_dataset = PRIMARY_DATASET_ONLY_ADAPTERS[adapter]
        if primary_dataset in all_datasets:
            return [primary_dataset]
        else:
            print(f"Warning: Primary dataset '{primary_dataset}' for adapter '{adapter}' not found in DATASETS list")
            return []

    return all_datasets


# ------------------------------
# Generic CSV helpers
# ------------------------------
def load_or_init_df(csv_path: Path, datasets: List[str]) -> pd.DataFrame:
    columns = ["adapter_name"] + datasets
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            # ensure columns present and in correct order
            for col in columns:
                if col not in df.columns:
                    df[col] = pd.NA
            df = df[columns]
            return df
        except Exception as e:
            print(f"Failed to read existing CSV ({csv_path}): {e}. Creating new DataFrame.")
    # new empty df
    return pd.DataFrame(columns=columns)


def save_df(df: pd.DataFrame, csv_path: Path):
    # coerce numeric columns where possible (leave adapter_name as-is)
    for col in df.columns[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.to_csv(csv_path, index=False)
    print(f"Saved CSV -> {csv_path}")


# ------------------------------
# Utility: normalize return from perplexity evaluator
# ------------------------------
def extract_perplexity(result: Any) -> Any:
    """
    Accepts various shapes returned by evaluate_by_perplexity and returns a numeric value or None.
    Handles:
      - float / int
      - dict with keys 'perplexity', 'ppl', 'perp'
      - tuple like (dict, meta) or (value, meta)
    """
    if result is None:
        return None
    # if tuple/list, take first element
    if isinstance(result, (list, tuple)) and len(result) > 0:
        candidate = result[0]
    else:
        candidate = result

    # if dict, try common keys
    if isinstance(candidate, dict):
        for k in ("perplexity", "ppl", "perp", "perplex"):
            if k in candidate:
                return candidate[k]
        # if single-value dict e.g. {'perplexity': 12.3} handled above; otherwise try to find a numeric
        for v in candidate.values():
            if isinstance(v, (int, float)):
                return v
        return None

    if isinstance(candidate, (float, int)):
        return candidate

    # otherwise no idea
    return None


# ------------------------------
# Helper: ensure adapter row exists and return updated df + index
# ------------------------------
def ensure_row_exists(df: pd.DataFrame, adapter_label: str) -> Tuple[pd.DataFrame, int]:
    """
    If a row for adapter_label exists return (df, idx).
    Otherwise append a new row and return (new_df, new_idx).
    """
    if "adapter_name" not in df.columns:
        # initialise columns if somehow missing
        df["adapter_name"] = pd.NA
    mask = df["adapter_name"].astype(str) == adapter_label
    if mask.any():
        idx = df.index[mask][0]
        return df, int(idx)
    # append new row
    new_row = {col: pd.NA for col in df.columns}
    new_row["adapter_name"] = adapter_label
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    idx = df.index[df["adapter_name"].astype(str) == adapter_label][0]
    return df, int(idx)


# ------------------------------
# Main: evaluate primary metric + perplexity; incremental & save after each adapter
# ------------------------------
def evaluate_incremental_with_perplexity(datasets, adapters, result_csv: Path, perp_csv: Path):
    # load or init both dataframes
    df_primary = load_or_init_df(result_csv, datasets)
    df_perp = load_or_init_df(perp_csv, datasets)

    for adapter in adapters:
        model_config = None  # Initialize to None
        adapter_label = "BASEMODEL" if adapter is None else adapter
        print(f"\n=== Adapter: {adapter_label} ===")

        # Get the datasets to evaluate for this specific adapter
        datasets_to_evaluate = get_datasets_for_adapter(adapter, datasets)

        if not datasets_to_evaluate:
            print(f"No datasets to evaluate for adapter '{adapter_label}'. Skipping.")
            continue

        print(f"Will evaluate on datasets: {datasets_to_evaluate}")

        # ensure rows exist in both dfs (and reassign returned dfs)
        df_primary, row_idx_primary = ensure_row_exists(df_primary, adapter_label)
        df_perp, row_idx_perp = ensure_row_exists(df_perp, adapter_label)

        # determine missing datasets for primary and perplexity (only for datasets_to_evaluate)
        existing_row_primary = df_primary.loc[row_idx_primary].copy()
        existing_row_perp = df_perp.loc[row_idx_perp].copy()

        missing_datasets_primary = [ds for ds in datasets_to_evaluate if pd.isna(existing_row_primary.get(ds, pd.NA))]
        missing_datasets_perp = [ds for ds in datasets_to_evaluate if pd.isna(existing_row_perp.get(ds, pd.NA))]

        # union of tasks to do for this adapter (if either primary or perp missing)
        missing_union = sorted(set(missing_datasets_primary) | set(missing_datasets_perp))
        if not missing_union:
            print(f"All required datasets already evaluated (primary & perplexity) for adapter '{adapter_label}'. Skipping.")
            continue

        # Only load/prepare model if there are datasets to evaluate
        try:
            model_config = ModelConfig()  # Create new ModelConfig instance
            tokenizer = model_config.get_tokenizer()

            if adapter is None:
                if hasattr(model_config, "get_base_model"):
                    model_config.get_base_model()
                else:
                    model_config.get_model()
            elif "lora" in adapter.lower():
                model_obj = getattr(model_config, "model", None) or model_config.get_model()
                if hasattr(model_obj, "load_adapter"):
                    model_obj.load_adapter(get_adapters_path() / adapter, adapter_name=adapter)
                if hasattr(model_obj, "set_adapter"):
                    model_obj.set_adapter(adapter)
            else:
                model_config.model = AutoModelForCausalLM.from_pretrained(
                    get_adapters_path() / adapter,
                    device_map="auto",
                )
        except Exception as e:
            print(f"Warning loading adapter/model for '{adapter_label}': {e}")

        model = getattr(model_config, "model", None) or model_config.get_model()

        # Evaluate missing_union; write primary and perp values when available
        for ds_name in missing_union:
            print(f"  -> Evaluating {ds_name} ... ", end="", flush=True)
            primary_value = pd.NA
            perp_value = pd.NA
            chosen = None
            dataset_obj = None
            try:
                evaluation_method = pick_eval_method(ds_name)
                dataset_obj = get_dataset(ds_name)

                # choose likely split keys (primary)
                if evaluation_method == "rouge":
                    if isinstance(dataset_obj, dict):
                        candidate_keys = ["qa_test"]
                        chosen = None
                        for k in candidate_keys:
                            if k in dataset_obj:
                                chosen = dataset_obj[k]
                                break
                        if chosen is None:
                            chosen = dataset_obj
                    else:
                        chosen = dataset_obj
                    score, _ = evaluate_by_rouge(model, tokenizer, chosen, batch_size=8)
                    primary_value = score["rougeL"]["fmeasure"]
                    print(f"ROUGE-L f = {primary_value:.4f}", end="")
                else:  # multiple choice
                    if isinstance(dataset_obj, dict):
                        candidate_keys = ["mc_test"]
                        chosen = None
                        for k in candidate_keys:
                            if k in dataset_obj:
                                chosen = dataset_obj[k]
                                break
                        if chosen is None:
                            chosen = dataset_obj
                    else:
                        chosen = dataset_obj
                    # evaluate_by_multiple_choice might return (dict, meta) or dict
                    mc_result = evaluate_by_multiple_choice(model, tokenizer, chosen, batch_size=8)
                    # handle either shape
                    if isinstance(mc_result, (list, tuple)) and len(mc_result) > 0:
                        mc_candidate = mc_result[0]
                    else:
                        mc_candidate = mc_result
                    if isinstance(mc_candidate, dict):
                        primary_value = mc_candidate.get("accuracy") or mc_candidate.get("acc") or pd.NA
                    elif isinstance(mc_candidate, (int, float)):
                        primary_value = float(mc_candidate)
                    else:
                        primary_value = pd.NA
                    if pd.notna(primary_value):
                        print(f" MC acc = {primary_value:.4f}", end="")
                    else:
                        print(" MC acc = N/A", end="")

                # now compute perplexity for the same chosen split (if chosen is set)
                try:
                    if chosen is not None:
                        perp_result = evaluate_by_perplexity(model, tokenizer, dataset_obj["qa_test"], batch_size=8)
                        perp_extracted = extract_perplexity(perp_result)
                        if perp_extracted is not None:
                            perp_value = float(perp_extracted)
                            print(f" | PPL = {perp_value:.4f}")
                        else:
                            print(" | PPL = N/A")
                    else:
                        print(" | PPL skipped (no chosen split)")
                except Exception as e:
                    print(f" | PPL error: {e}")
                    perp_value = pd.NA

            except Exception as e:
                print(f" ERROR: {e}")
                primary_value = pd.NA
                perp_value = pd.NA

            # write values into dfs at the row index (only overwrite if we actually computed something)
            if pd.notna(primary_value):
                df_primary.at[row_idx_primary, ds_name] = primary_value

            if pd.notna(perp_value):
                df_perp.at[row_idx_perp, ds_name] = perp_value

            # Clean up dataset_obj
            try:
                if dataset_obj is not None:
                    del dataset_obj
            except Exception:
                pass
            torch.cuda.empty_cache()

        # Clean up model_config after processing all datasets for this adapter
        if model_config is not None:
            try:
                del model_config
            except Exception:
                pass
            torch.cuda.empty_cache()

        # After finishing this adapter, save both CSVs
        save_df(df_primary, result_csv)
        save_df(df_perp, perp_csv)

    return df_primary, df_perp


# ------------------------------
# Plotting helpers (unchanged; read primary CSV to plot)
# ------------------------------
def get_color_scale(color_name):
    if color_name == "purple":
        return ["#f2e5ff", "#8000ff"]
    elif color_name == "blue":
        return ["#e5f0ff", "#1f77b4"]
    elif color_name == "turquoise":
        return ["#e0f7f7", "#00cccc"]
    else:
        return ["#ffffff", "#888888"]


def color_plotly_matrix(df: pd.DataFrame):
    fill_colors = []
    text_values = []

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            fill_colors.append(["white"] * len(df[col]))
            text_values.append(df[col].astype(str).tolist())
            continue

        values = df[col].astype(float)
        min_val = values.min(skipna=True)
        max_val = values.max(skipna=True)

        if col.startswith("nlg"):
            color_name = "turquoise"
        elif col.startswith("nlu"):
            color_name = "blue"
        elif col.startswith("qa"):
            color_name = "purple"
        else:
            color_name = "gray"

        scale = get_color_scale(color_name)
        norm_values = (values - min_val) / (max_val - min_val + 1e-8)

        base_rgb = np.array([int(scale[0][i: i + 2], 16) for i in (1, 3, 5)])
        top_rgb = np.array([int(scale[1][i: i + 2], 16) for i in (1, 3, 5)])

        column_colors = []
        column_texts = []

        for i, val in enumerate(norm_values):
            if np.isnan(val):
                color = "rgb(255,255,255)"
                text = ""
            else:
                rgb = (1 - val) * base_rgb + val * top_rgb
                color = f"rgb({int(rgb[0])}, {int(rgb[1])}, {int(rgb[2])})"
                adapter_name = df.iloc[i, 0]
                matches_diagonal = col in str(adapter_name)
                text_val = df[col].iloc[i]
                text = (
                    f"<b>{text_val:.4f}</b>"
                    if matches_diagonal and pd.notna(text_val)
                    else (f"{text_val:.4f}" if pd.notna(text_val) else "")
                )
            column_colors.append(color)
            column_texts.append(text)

        fill_colors.append(column_colors)
        text_values.append(column_texts)

    return fill_colors, text_values


def wrap_on_underscore(s):
    return "<br>".join(s.split("_"))


def plot_table_and_save(csv_path: Path, html_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError("Evaluation CSV not found. Run evaluation first.")
    df = pd.read_csv(csv_path)
    # ensure adapter_name is str
    df["adapter_name"] = df["adapter_name"].astype(str)
    fill_colors, text_values = color_plotly_matrix(df)
    wrapped_headers = [wrap_on_underscore(col) for col in df.columns]

    fig = go.Figure(
        data=[
            go.Table(
                columnwidth=[300] + [80] * (len(df.columns) - 1),
                header=dict(
                    values=wrapped_headers,
                    align="left",
                    fill_color="lightgrey",
                    font=dict(size=14, color="black"),
                    height=60,
                ),
                cells=dict(
                    values=text_values,
                    fill_color=fill_colors,
                    align="left",
                    font=dict(color="black", size=13),
                    height=40,
                ),
            )
        ]
    )

    fig.update_layout(
        autosize=False,
        width=max(900, 100 + 80 * len(df.columns)),
        height=1000,
        margin=dict(l=20, r=20, t=40, b=20),
    )

    fig.write_html(str(html_path))
    print(f"Saved HTML -> {html_path}")


# ------------------------------
# MAIN
# ------------------------------
if __name__ == "__main__":
    df_primary, df_perp = evaluate_incremental_with_perplexity(
        DATASETS, ADAPTERS, CSV_PATH, PERP_CSV_PATH
    )
    try:
        plot_table_and_save(CSV_PATH, HTML_PATH)
    except FileNotFoundError:
        print("CSV not found for plotting - no plot generated.")
    try:
        fix_permissions(OUT_DIR)
    except Exception:
        pass
