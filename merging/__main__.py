import json
import argparse
from argparse import Namespace as parserArguments

from benchmark.profiler import NvidiaProfiler

from tp_helper import (
    ModelConfig,
    get_merged_adapter_path,
    get_dataset

)
from tp_helper.experiments import Scenario, get_adapters_datasets, test_scenario
from merging import (
    MergingArguments,
    peft_merge,
    hyperparameter_search_peft_merge,
    MergeMethod,
    MergingConfig
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Adapter Merging CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--merging-method",
        type=str,
        required=True,
        choices=list(MergeMethod),
        help="Merging method to use"
    )
    parser.add_argument("--source-adapters", type=str, nargs=2, help="List of adapter names to merge")
    parser.add_argument(
        "--optimization-dataset", type=str, required=False, default=None,
        help="Dataset for optimization. e.g. balanced_<a>_<b>_qa_validation"
    )
    parser.add_argument(
        "--hyperparameter-search", type=str, required=False, default=None,
        choices=["grid", "bo", "ng", "none"], help="Hyperparameter search method"
    )
    parser.add_argument("--optimization-validation", type=str, required=False, default="perplexity")
    parser.add_argument("--weights", type=float, nargs="+", default=None)
    parser.add_argument("--weight-grid-bounds", type=float, nargs=2, default=(0, 1.51))
    parser.add_argument("--weight-grid-step", type=float, default=0.5)
    parser.add_argument("--density", type=float, default=0.9)
    parser.add_argument("--scenario", type=str, default=None, choices=list(Scenario),
                        help="Predefined scenario to use. Overrides source adapters and datasets to evaluate.")

    args = parser.parse_args()
    if args.hyperparameter_search == "none":
        args.hyperparameter_search = None
    if args.scenario:
        adapters, dataset = get_adapters_datasets(args.scenario)
        args.source_adapters = adapters
        args.optimization_dataset = dataset
    if args.weights == None:
        args.weights = [1 / len(args.source_adapters)] * len(args.source_adapters)
    return args


def parse_input_args_to_merging_args(args: parserArguments) -> MergingConfig:
    adapter_folder_name = f"{args.merging_method}_{args.scenario}{('_' + args.hyperparameter_search) if args.hyperparameter_search else ''}"
    print(f"Adapters will be saved to: {adapter_folder_name}")

    output_folder = get_merged_adapter_path() / adapter_folder_name

    if args.optimization_dataset:
        dataset = args.optimization_dataset

    if args.hyperparameter_search and not args.optimization_dataset:
        raise ValueError("Hyperparameter search requires an optimization dataset.")

    merging_arguments = MergingArguments(
        output_folder=output_folder,
        source_adapter_names=args.source_adapters,
        weights=args.weights,
        hyperparameter_search=args.hyperparameter_search,
        weight_grid_bounds=args.weight_grid_bounds,
        weight_grid_step=args.weight_grid_step,
        optimization_dataset=args.optimization_dataset,
        optimization_validation=args.optimization_validation,
        dataset=dataset,
    )

    return MergingConfig(
        merging_method=args.merging_method,
        density=args.density,
        merging_args=merging_arguments,
    )


def get_split_name(dataset_name: str, split_basename: str = "test"):
    return "qa_" + split_basename


def run_merging(
    profiler,
    model_config,
    merging_args,
    merging_method,
    density,
    hyper_search=False,
    scenario: Scenario = None,
):
    flop_list = []

    model_config.reset_to_base_model()

    if hyper_search:
        split_name = get_split_name(merging_args.optimization_dataset, "validation")
        optimization_dataset = get_dataset(merging_args.optimization_dataset)[split_name]

        model, best_weights, scores, flops = hyperparameter_search_peft_merge(
            model_config=model_config,
            profiler=profiler,
            args=merging_args,
            validation_dataset=optimization_dataset,
            validation_method=merging_args.optimization_validation,
            merging_method=merging_method,
            hyperparameter_search=merging_args.hyperparameter_search,
            density=density,
        )
        if isinstance(flops, list):
            flop_list.extend(flops)
        else:
            flop_list.append(flops)

    else:
        model, flops = peft_merge(model_config, profiler, merging_args, merging_method, density)
        flop_list.append(flops)
        best_weights, scores = merging_args.weights, None

    suffix = f"_{str(density).replace('.', '_')}" if density != 1.0 else ""
    merged_adapter_name = f"{merging_method}{suffix}"
    save_directory = merging_args.output_folder / merged_adapter_name
    model.save_pretrained(save_directory)
    model.set_adapter(merged_adapter_name)

    eval_results = test_scenario(scenario, model, tokenizer=model_config.tokenizer)

    nested = save_directory / merged_adapter_name
    if nested.exists() and nested.is_dir():
        for item in nested.iterdir():
            target = save_directory / item.name
            if target.exists():
                target.unlink()
            item.rename(target)
        nested.rmdir()

    experiment_config = {
        "eval_results": eval_results,
        "merging_method": str(merging_method),
        "hyperparameter_search": merging_args.hyperparameter_search if hyper_search else None,
        "source_adapters": merging_args.source_adapter_names,
        "weights": best_weights,
        "density": density,
        "flops": flops,
    }

    if hyper_search:
        experiment_config["search"] = {
            "best_weights": best_weights, "scores": scores
        }

    return experiment_config, flop_list


def main():
    args = parse_args()
    merging_config = parse_input_args_to_merging_args(args)

    merging_args = merging_config.merging_args
    merging_method = merging_config.merging_method
    density = merging_config.density

    profiler_cache_path = merging_args.output_folder / "profiler_cache.csv"

    with NvidiaProfiler(interval=1000, cache_file=str(profiler_cache_path), force_cache=True) as profiler:
        model_config = ModelConfig()

        profiler.record_step("merging_start")
        experiment_config, flop_list = run_merging(
            None, model_config, merging_args, merging_method, density, hyper_search=bool(args.hyperparameter_search), scenario=args.scenario
        )
        profiler.record_step("merging_end")

    tmp_prof = NvidiaProfiler.from_cache(cache_file=profiler_cache_path)
    total_energy = tmp_prof.get_total_energy(record_steps=["merging_start"])

    (merging_args.output_folder / "experiment_config.json").write_text(json.dumps(
        {**experiment_config, "energy_summary": total_energy}, indent=4))
    (merging_args.output_folder / "flops.json").write_text(json.dumps(flop_list, indent=4))


if __name__ == "__main__":
    main()
