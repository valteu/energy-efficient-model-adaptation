from pathlib import Path
import argparse
from argparse import Namespace as parserArguments

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch

from tp_helper import ModelConfig, get_dataset, get_adapter_pool_path, fix_permissions
from evaluation import evaluate_by_rouge, evaluate_by_multiple_choice, evaluate_by_perplexity
from tp_helper.flops import ModelType


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate and visualize adapter performance",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--adapter-directory",
        type=str,
        default="",
        help="Directory containing the adapters to evaluate"
    )
    parser.add_argument(
        "--evaluation-method",
        type=str,
        default="rouge",
        choices=["rouge", "mc", "perplexity"],
        help="Evaluation method to use"
    )
    parser.add_argument(
        "--dataset-names",
        type=str,
        nargs="+",
        required=True,
        help="Color scheme for the evaluation matrix"
    )
    return parser.parse_args()


def get_adapters(adapter_directory: Path):
    return [path.name for path in adapter_directory.iterdir() if path.is_dir()]


def evaluate_matrix(adapters_to_evaluate: list, adapter_directory: Path, args: parserArguments):
    model_config = ModelConfig()
    tokenizer = model_config.get_tokenizer()
    model = model_config.get_model()
    datasets = args.dataset_names

    df = pd.DataFrame(columns=["adapter_name"] + datasets)

    models_for_evaluation = ["BASEMODEL"] + adapters_to_evaluate

    for mod in models_for_evaluation:
        model_config.reset_to_base_model()
        model = model_config.get_model()
        if not mod == "BASEMODEL":
            if "merged" in adapter_directory.parts:
                model_config.load_merged_adapter(adapter_path=adapter_directory / mod, adapter_name=mod)
                model.set_adapter(mod)

            else:
                model_config.load_best_adapter_checkpoint(mod, source="custom", custom_path=adapter_directory)

        results = [mod]

        for dataset in datasets:
            print(f"Evaluate {dataset} with adapter {mod}")
            dataset_name = dataset
            evaluation_method = args.evaluation_method
            dataset = get_dataset(dataset_name)
            if evaluation_method == "rouge":
                results.append(evaluate_by_rouge(model, tokenizer, dataset["qa_test"], model_type=ModelType.LORA if mod != "BASEMODEL" else None)[0]["rougeL"]["fmeasure"])
            elif evaluation_method == "mc":
                results.append(evaluate_by_multiple_choice(model, tokenizer, dataset["mc_test"])[0]["accuracy"])
            elif evaluation_method == "perplexity":
                results.append(evaluate_by_perplexity(model, tokenizer, dataset["qa_test"], model_type=ModelType.LORA if mod != "BASEMODEL" else None)[0])
            del dataset
            torch.cuda.empty_cache()
        df.loc[len(df)] = results
    df.to_csv(adapter_directory / f"evaluation_results_{args.evaluation_method}.csv", index=False)
    return df


def color_plotly_matrix(df: pd.DataFrame, evaluation_method: str):
    fill_colors = []
    text_values = []

    def value_to_rgb(val: float, min_val: float, max_val: float, invert: bool = False):
        norm_val = (val - min_val) / (max_val - min_val + 1e-8)
        if invert:
            norm_val = 1 - norm_val

        if norm_val <= 0.5:
            r = 255
            g = int(2 * norm_val * 255)
            b = 0
        else:
            r = int(255 * (1 - 2 * (norm_val - 0.5)))
            g = 255
            b = 0
        return f"rgb({r},{g},{b})"

    fill_colors.append(["white"] * len(df))
    text_values.append(df.iloc[:, 0].tolist())

    for col in df.columns[1:]:
        values = df[col].astype(float)
        min_val = values.min(skipna=True)
        max_val = values.max(skipna=True)

        invert = evaluation_method == "perplexity"
        best_val = min_val if invert else max_val

        column_colors = []
        column_texts = []

        for val in values:
            if pd.isna(val):
                color = "lightgrey"
                text = "<b style='color:red'>N/A</b>"
            else:
                color = value_to_rgb(val, min_val, max_val, invert=invert)
                if np.isclose(val, best_val):
                    text = f"<b>{val:.3f}</b>"
                else:
                    text = f"{val:.3f}"
            column_colors.append(color)
            column_texts.append(text)

        fill_colors.append(column_colors)
        text_values.append(column_texts)

    return fill_colors, text_values


def plot_evaluation_matrix(adapter_directory: Path, args: parserArguments):
    try:
        df = pd.read_csv(adapter_directory / f"evaluation_results_{args.evaluation_method}.csv")
    except FileNotFoundError:
        raise FileNotFoundError("Evaluation results CSV not found. Please run the evaluation first.")

    fill_colors, text_values = color_plotly_matrix(df, args.evaluation_method)

    def wrap_on_underscore(s):
        return "<br>".join(s.split("_"))

    wrapped_headers = [wrap_on_underscore(col) for col in df.columns]

    fig = go.Figure(data=[go.Table(
        columnwidth=[300] + [80] * (len(df.columns) - 1),
        header=dict(
            values=wrapped_headers,
            align='left',
            fill_color='lightgrey',
            font=dict(size=14, color='black'),
            height=60
        ),
        cells=dict(
            values=text_values,
            fill_color=fill_colors,
            align='left',
            font=dict(color='black', size=13),
            height=40
        ))
    ])

    fig.update_layout(
        autosize=False,
        width=max(900, 100 + 80 * len(df.columns)),
        height=1000,
        margin=dict(l=20, r=20, t=40, b=20)
    )

    fig.write_html(str(adapter_directory / f"evaluation_matrix_{args.evaluation_method}_colored.html"))
    fix_permissions(adapter_directory)


def main():
    args = parse_args()
    adapters = get_adapters(get_adapter_pool_path() / args.adapter_directory)
    evaluate_matrix(adapters, get_adapter_pool_path() / args.adapter_directory, args)
    plot_evaluation_matrix(get_adapter_pool_path() / args.adapter_directory, args)


if __name__ == "__main__":
    main()
