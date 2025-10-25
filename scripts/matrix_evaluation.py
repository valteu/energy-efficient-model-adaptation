from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch

from tp_helper import ModelConfig, get_dataset, get_adapter_pool_path, fix_permissions
from evaluation import evaluate_by_rouge, evaluate_by_multiple_choice


def get_color_scale(color_name):
    if color_name == "purple":
        return ['#f2e5ff', '#8000ff']
    elif color_name == "blue":
        return ['#e5f0ff', '#1f77b4']
    elif color_name == "turquoise":
        return ['#e0f7f7', '#00cccc']
    else:
        return ['#ffffff', '#888888']


def generate_adapter_mapping(adapter_directory):
    adapter_pool = adapter_directory
    adapters_from_pool = [path.name for path in adapter_pool.iterdir() if path.is_dir()]

    adapters_to_evaluate = {}
    evaluation_mapping = {
        "qa": "rouge",
        "nlu": "mc",
        "nlg": "rouge"
    }
    for adapter in adapters_from_pool:
        dataset_name = "_".join(adapter.split("_")[:-2])
        evaluation_method = evaluation_mapping[adapter.split("_")[0]]
        adapters_to_evaluate[adapter] = {dataset_name: evaluation_method}

    return adapters_to_evaluate


def evaluate_matrix(adapters_to_evaluate: dict, adapter_directory: Path):
    model_config = ModelConfig()
    tokenizer = model_config.get_tokenizer()
    model = model_config.get_model()
    dataset_information = list(adapters_to_evaluate.values())

    df = pd.DataFrame(columns=["adapter_name"] + [list(dataset.keys())[0] for dataset in dataset_information])

    models_for_evaluation = ["BASEMODEL"] + list(adapters_to_evaluate.keys())

    for model in models_for_evaluation:
        if not model == "BASEMODEL":
            model_config.load_best_adapter_checkpoint(model)
        else:
            model_config.get_base_model()

        results = [model]

        for dataset in dataset_information:
            print(f"Evaluate {dataset} with adapter {model}")
            (dataset_name, evaluation_method), = dataset.items()
            dataset = get_dataset(dataset_name)
            if evaluation_method == "rouge":
                results.append(evaluate_by_rouge(model, tokenizer, dataset["qa_validation"])["rougeL"]["fmeasure"])
            elif evaluation_method == "mc":
                results.append(evaluate_by_multiple_choice(model, tokenizer, dataset["mc_validation"])["accuracy"])
            del dataset
            torch.cuda.empty_cache()
        df.loc[len(df)] = results
    df.to_csv(adapter_directory / "evaluation_results.csv", index=False)
    return df


def extract_dataset_name(adapter_name):
    return "_".join(adapter_name.split("_")[:3])


def wrap_column_header(name, width=20):
    """Wrap long column names using <br> every `width` characters."""
    return "<br>".join([name[i:i + width] for i in range(0, len(name), width)])


def color_plotly_matrix(df: pd.DataFrame):
    fill_colors = []
    text_values = []

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            fill_colors.append(['white'] * len(df[col]))
            text_values.append(df[col].tolist())
            continue

        values = df[col].astype(float)
        min_val = values.min()
        max_val = values.max()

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

        base_rgb = np.array([int(scale[0][i:i + 2], 16) for i in (1, 3, 5)])
        top_rgb = np.array([int(scale[1][i:i + 2], 16) for i in (1, 3, 5)])

        column_colors = []
        column_texts = []

        for i, val in enumerate(norm_values):
            rgb = (1 - val) * base_rgb + val * top_rgb
            color = f'rgb({int(rgb[0])}, {int(rgb[1])}, {int(rgb[2])})'

            adapter_name = df.iloc[i, 0]
            matches_diagonal = col in adapter_name

            text = f"<b>{df[col].iloc[i]}</b>" if matches_diagonal else f"{df[col].iloc[i]}"
            column_colors.append(color)
            column_texts.append(text)

        fill_colors.append(column_colors)
        text_values.append(column_texts)

    return fill_colors, text_values


def plot_evaluation_matrix(adapter_directory: Path):
    try:
        df = pd.read_csv(adapter_directory / "evaluation_results.csv")
    except FileNotFoundError:
        # adapters_to_evaluate = generate_adapter_mapping(adapter_directory)
        # df = evaluate_matrix(adapters_to_evaluate, adapter_directory)
        raise FileNotFoundError("Evaluation results CSV not found. Please run the evaluation first.")

    fill_colors, text_values = color_plotly_matrix(df)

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

    fig.write_html(str(adapter_directory / "evaluation_matrix_colored.html"))
    fix_permissions(adapter_directory)


if __name__ == "__main__":
    mapping = generate_adapter_mapping(get_adapter_pool_path())
    evaluate_matrix(mapping, get_adapter_pool_path())
    plot_evaluation_matrix(get_adapter_pool_path())
