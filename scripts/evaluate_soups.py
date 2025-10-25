import torch
import os
import json
from tp_helper import ModelConfig, get_dataset
from merging.modules.lora import LoraSoupsLayer
from peft.tuners.lora.layer import Linear
import pandas as pd
from tqdm import tqdm

from evaluation.generation import evaluate_by_rouge
from tp_helper import get_soups_path


def summarize_soups_weights(model):
    soups_weights = {}
    for n, m in model.named_modules():
        if isinstance(m, LoraSoupsLayer):
            if m.extra_weights in ["one", "veraA", "veraB"]:
                wts = torch.cat(list(m.soups_alphas.values()), dim=0)
                softmax_wts = m.softmax(wts)
                for adapter_name, w in zip(m.soups_adapters, softmax_wts):
                    if adapter_name not in soups_weights:
                        soups_weights[adapter_name] = []
                    w_val = w.item() if isinstance(w, torch.Tensor) and w.dim() == 0 else w.mean().item()
                    soups_weights[adapter_name].append(w_val)
            elif m.extra_weights == "all":
                wts = torch.cat(list(m.soups_alphas.values()), dim=0)
                for adapter_name, w in zip(m.soups_adapters, wts):
                    if adapter_name not in soups_weights:
                        soups_weights[adapter_name] = []
                    w_val = w.item() if isinstance(w, torch.Tensor) and w.dim() == 0 else w.mean().item()
                    soups_weights[adapter_name].append(w_val)

            if hasattr(m, 'soups_alphas_A'):
                for adapter_name in m.soups_adapters:
                    key = f"{adapter_name}_veraA"
                    if key not in soups_weights:
                        soups_weights[key] = []
                    w_val = m.soups_alphas_A[adapter_name].mean().item()
                    soups_weights[key].append(w_val)

            if hasattr(m, 'soups_alphas_B'):
                for adapter_name in m.soups_adapters:
                    key = f"{adapter_name}_veraB"
                    if key not in soups_weights:
                        soups_weights[key] = []
                    w_val = m.soups_alphas_B[adapter_name].mean().item()
                    soups_weights[key].append(w_val)

    soups_weights = {k: sum(v) / len(v) for k, v in soups_weights.items()}
    return soups_weights


def replace_linear_modules(model, extra_args, adapter_names, extra_weights):
    for name, module in list(model.named_modules()):
        if isinstance(module, Linear):
            args = extra_args.copy()
            new_layer = LoraSoupsLayer(
                adapter_names=adapter_names,
                base_layer=module.base_layer,
                extra_weights=extra_weights,
                **args
            )
            name_parts = name.split('.')
            parent = model
            for part in name_parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, name_parts[-1], new_layer)
    return model


def prepare_soups_model(model_config, adapters, merging_method, name, extra_weights):
    model_config.model = replace_linear_modules(
        model_config.model,
        extra_args={
            'num_adapters': len(adapters),
            'merge_type': merging_method,
            "adapter_name": "help_adapter",
            "r": 16
        },
        adapter_names=adapters,
        extra_weights=extra_weights
    )

    for adapter in adapters:
        model_config.load_best_adapter_checkpoint(adapter)
    for n, p in model_config.model.named_parameters():
        if hasattr(p, 'requires_grad'):
            if 'soups_alphas' in n:
                p.requires_grad = True
            else:
                p.requires_grad = False
    adapter_names = adapters
    for n, m in model_config.model.named_modules():
        if isinstance(m, LoraSoupsLayer):
            m.soups_adapters = adapter_names
    return model_config.model


def adapters():
    return list(get_soups_path().glob("lora_soups**"))
    # return [get_soups_path() / "lora_soups_nlg_rocstories_title_answer_generation_0_001_one"]


def datasets():
    return [
        "nlg_rocstories_title_answer_generation",
        "qa_mmlu_elementary_mathematics",
        "../merging_datasets/balanced_merged_nlg_math_rocstory_titles",
        "../merging_datasets/unbalanced_merged_nlg_math_rocstory_titles"
    ]


def find_best_checkpoint(adapter_path, model_config, dataset):
    checkpoints = list(adapter_path.glob("checkpoint-*"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {adapter_path}")

    best_checkpoint = None
    best_score = float('-inf')
    for checkpoint in checkpoints:
        if (checkpoint / "pytorch_model.bin").exists():
            soups_weights_path = checkpoint / "pytorch_model.bin"
            soups_weights = torch.load(soups_weights_path)
            model_config.model.load_state_dict(
                soups_weights,
                strict=False
            )
            score = evaluate_by_rouge(
                model=model_config.model,
                tokenizer=model_config.get_tokenizer(),
                dataset=dataset,
                batch_size=16
            )["rougeL"]["fmeasure"]
            print(f"Checkpoint: {checkpoint}, Score: {score}")
            if score > best_score:
                best_score = score
                best_checkpoint = checkpoint

    if best_checkpoint:
        soups_weights_path = best_checkpoint / "pytorch_model.bin"
        if not (adapter_path / "pytorch_model.bin").exists():
            model_config.model.load_state_dict(
                torch.load(soups_weights_path),
                strict=False
            )
            torch.save(
                model_config.model.state_dict(),
                adapter_path / "pytorch_model.bin"
            )
            print(f"Best checkpoint found: {best_checkpoint} with score {best_score}")


CSV_PATH = "results.csv"
write_header = not os.path.exists(CSV_PATH)

if __name__ == "__main__":
    target_adapters = adapters()
    datasets = datasets()
    adapters = [
        "nlg_rocstories_title_answer_generation_lora_v1",
        "qa_mmlu_elementary_mathematics_lora_v1"
    ]
    train_dataset_dict = {
        "merging_datasets_balanced_merged_nlg_math_rocstory_titles": get_dataset("../merging_datasets/balanced_merged_nlg_math_rocstory_titles")["qa_validation"],
        "merging_datasets_unbalanced_merged_nlg_math_rocstory_titles": get_dataset("../merging_datasets/unbalanced_merged_nlg_math_rocstory_titles")["qa_validation"],
        "nlg_rocstories_title_answer_generation": get_dataset("nlg_rocstories_title_answer_generation")["qa_validation"],
    }

    for target_adapter in target_adapters:
        if not str(target_adapter).endswith("veraB"):
            continue
        model_config = ModelConfig()
        model_config.load_best_adapter_checkpoint("qa_mmlu_astronomy_lora_v1")
        model_config.model = prepare_soups_model(
            model_config,
            adapters,
            merging_method="cat",
            name="soups",
            extra_weights=str(target_adapter).split("_")[-1] if "_" in str(target_adapter) else None
        )
        val_ds = None
        for dataset_name, dataset in train_dataset_dict.items():
            if dataset_name in str(target_adapter):
                val_ds = dataset
                break

        if not (target_adapter / "pytorch_model.bin").exists():
            find_best_checkpoint(target_adapter, model_config, val_ds)

        target_adapter_bin = str(target_adapter / "pytorch_model.bin")

        state_dict = torch.load(
            target_adapter_bin,
            map_location=model_config.model.device
        )
        model_config.model.load_state_dict(state_dict, strict=False)

        soups_weights = {}
        for n, m in model_config.model.named_modules():
            if isinstance(m, LoraSoupsLayer):
                if m.extra_weights in ["one", "veraA", "veraB"]:
                    wts = torch.cat(list(m.soups_alphas.values()), dim=0)
                    softmax_wts = m.softmax(wts)
                    for adapter_name, w in zip(m.soups_adapters, softmax_wts):
                        if adapter_name not in soups_weights:
                            soups_weights[adapter_name] = {}
                        w_val = w.item() if isinstance(w, torch.Tensor) and w.dim() == 0 else w.mean().item()
                        soups_weights[adapter_name][n] = w_val
        print(soups_weights)

        print(summarize_soups_weights(model_config.model))
        for key, value in soups_weights.items():
            print(f"{key}: {sum(value.values()) / len(value)}")

        with open(f"soups_weights_{str(target_adapter.name)}.json", "w") as f:
            json.dump(soups_weights, f, indent=4)

        row = {"adapter": target_adapter}
        for dataset_name in tqdm(datasets):
            dataset = get_dataset(dataset_name)["qa_validation"]
            scores = evaluate_by_rouge(
                model=model_config.model,
                tokenizer=model_config.get_tokenizer(),
                dataset=dataset,
                batch_size=16
            )
            fmeasure = scores["rougeL"]["fmeasure"]
            row[dataset_name] = fmeasure

        pd.DataFrame([row]).to_csv(CSV_PATH, mode='a', index=False, header=write_header)
        write_header = False
        del model_config
