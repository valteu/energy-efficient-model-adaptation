import json
from datasets import Dataset
from tqdm import tqdm
import numpy
import random
import nevergrad as ng
from peft.utils.save_and_load import set_peft_model_state_dict, get_peft_model_state_dict
from peft import get_peft_model, PeftConfig
from functools import partial
from typing import List
import copy

from tp_helper import ModelConfig, get_dataset, get_adapters_path, get_merged_adapter_path
from tp_helper.experiments import Scenario, get_adapters_datasets, test_scenario
from evaluation import evaluate_by_perplexity
from benchmark.profiler import NvidiaProfiler


def load_base_model_and_lora_modules(lora_module_list: List[str]):
    model_config = ModelConfig()

    model = model_config.get_model()
    tokenizer = model_config.get_tokenizer()

    print("> Begin to load lora modules")
    cache = {}

    first_adapter_path = get_adapters_path() / lora_module_list[0]
    peft_config = PeftConfig.from_pretrained(first_adapter_path)
    peft_model = get_peft_model(model, peft_config)

    for peft_model_id in tqdm(lora_module_list):
        print("> Loading {} ...".format(peft_model_id))
        adapter_path = get_adapters_path() / peft_model_id
        # load_adapter returns _IncompatibleKeys, not the model
        peft_model.load_adapter(adapter_path, adapter_name=peft_model_id)
        peft_model.set_adapter(peft_model_id)
        # Use peft_model to get state dict, not the return value of load_adapter
        cache[peft_model_id] = copy.deepcopy(get_peft_model_state_dict(peft_model))

        try:
            for key in cache[lora_module_list[0]].keys():
                assert cache[lora_module_list[0]][key].shape == cache[peft_model_id][key].shape
        except Exception as e:
            print(f"> Error when loading {peft_model_id}: {e}")
            raise e

    return peft_model, tokenizer, cache


def default_l1_regularization(weights):
    """
    Get the L1 regularization term for the weights
    """
    sum_of_squares = sum([abs(x) for x in weights]) / len(weights)
    return 0.05 * sum_of_squares


def get_score(weights, model, cache, example_dataset, batch_size, get_loss, get_regular, tokenizer, profiler=None, flops_accumulator=None):
    print(f"> Evaluating weights: {weights}")
    final_state_dict = {}
    lora_module_list = list(cache.keys())
    keys = cache[lora_module_list[0]].keys()
    for i, peft_model_id in enumerate(lora_module_list):
        lora_state_dict = cache[peft_model_id]
        if i == 0:
            for key in keys:
                final_state_dict[key] = weights[i] * lora_state_dict[key]
        else:
            for key in keys:
                final_state_dict[key] = (
                    final_state_dict[key] + weights[i] * lora_state_dict[key]
                )
    set_peft_model_state_dict(model, final_state_dict)

    loss, flops = get_loss(model, tokenizer, example_dataset, batch_size)
    if flops_accumulator is not None:
        flops_accumulator.append(flops)

    metric_val = loss + get_regular(weights)

    return metric_val


def get_final_weights(weights, lora_module_list, cache):
    final_state_dict = {}
    keys = cache[lora_module_list[0]].keys()
    for i, peft_model_id in enumerate(lora_module_list):
        lora_state_dict = cache[peft_model_id]
        if i == 0:
            for key in keys:
                final_state_dict[key] = weights[i] * lora_state_dict[key]
        else:
            for key in keys:
                final_state_dict[key] = (
                    final_state_dict[key] + weights[i] * lora_state_dict[key]
                )
    return final_state_dict


def lorahub_learning(
    lora_module_list: List[str],
    dataset: Dataset,
    max_inference_step: int,
    model_name_or_path=None,
    batch_size=None,
    get_loss=evaluate_by_perplexity,
    get_regular=default_l1_regularization,
    profiler=None,
    seed=42
):
    random.seed(seed)
    numpy.random.seed(seed)

    number_of_loras = len(lora_module_list)
    if number_of_loras == 0:
        print("> No LoRA modules are provided. Please provide at least one LoRA module.")
        return None, None, None, None

    model, tokenizer, cache = load_base_model_and_lora_modules(lora_module_list)

    flops_accumulator = []

    get_score_partial = partial(
        get_score,
        model=model,
        cache=cache,
        example_dataset=dataset,
        batch_size=batch_size,
        get_loss=get_loss,
        get_regular=get_regular,
        tokenizer=tokenizer,
        profiler=profiler,
        flops_accumulator=flops_accumulator
    )

    instrum = ng.p.Array(
        init=[0] * number_of_loras,
        upper=[1.5] * number_of_loras,
        lower=[-1.5] * number_of_loras,
    )
    optimizer = ng.optimizers.NGOpt(parametrization=instrum, budget=max_inference_step)
    print("> Begin to perform gradient-free optimization ...")
    recommendation = optimizer.minimize(get_score_partial, verbosity=1)
    final_lora = get_final_weights(recommendation.value, lora_module_list, cache)

    set_peft_model_state_dict(model, final_lora)
    model = model.merge_and_unload()

    return recommendation.value, model, tokenizer, flops_accumulator


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario", type=str, choices=list(Scenario), required=True, help="Predefined scenario to use."
    )
    parser.add_argument(
        "--max-inference-step", type=int, default=25, help="Maximum number of inference steps for optimization."
    )
    args = parser.parse_args()
    adapters, dataset_name = get_adapters_datasets(args.scenario)
    dataset = get_dataset(dataset_name)

    path = get_merged_adapter_path() / f"lora_hub_{args.scenario}"

    profiler_cache_path = path / "profiler_cache.csv"

    with NvidiaProfiler(
        interval=100,
        cache_file=profiler_cache_path,
        force_cache=True,
    ) as profiler:

        profiler.record_step("merging_start")
        weights, model, tokenizer, flops = lorahub_learning(
            adapters,
            dataset["qa_validation"],
            max_inference_step=25,
            batch_size=16
        )
        profiler.record_step("merging_end")

    tmp_prof = NvidiaProfiler.from_cache(cache_file=profiler_cache_path)
    total_energy = tmp_prof.get_total_energy(record_steps=["merging_start"])

    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    score = test_scenario(args.scenario, model, tokenizer)
    print(f"> Final score: {score}")

    def ensure_list(x):
        return x.tolist() if hasattr(x, "tolist") else x

    with open(path / "experiment_config.json", "w") as f:
        json.dump(
            {
                "adapters": adapters,
                "weights": ensure_list(weights),
                "score": score,
                "energy": total_energy,
            },
            f,
            indent=2
        )
