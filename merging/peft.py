import numpy as np
from bayes_opt import BayesianOptimization
import nevergrad as ng
from peft import PeftModel
from benchmark.profiler import NvidiaProfiler
from tp_helper import ModelConfig, get_adapters_path
from tp_helper.flops import ModelType, get_merge_flops
from .merging_arguments import MergingArguments, MergeMethod
from evaluation.generation import evaluate_by_perplexity
from itertools import product


def peft_merge(
    model_config: ModelConfig,
    profiler: NvidiaProfiler,
    args: MergingArguments,
    merging_method: MergeMethod,
    density: float = 0.9
) -> PeftModel:
    model_config.model = PeftModel.from_pretrained(
        model_config.get_model(),
        get_adapters_path() / args.source_adapter_names[0],
        adapter_name="default",
    )
    for adapter in args.source_adapter_names:
        model_config.model.load_adapter(str(get_adapters_path() / adapter), adapter_name=adapter.replace(".", "_"))
    peft_model = model_config.get_model()

    if profiler:
        profiler.record_step(f"peft_merge_internal_start_{merging_method}_{density}")

    suffix = f"_{str(density).replace('.', '_')}" if density != 1.0 else ""
    peft_model.add_weighted_adapter(
        adapters=args.source_adapter_names,
        weights=args.weights,
        adapter_name=f"{merging_method}{suffix}",
        combination_type=merging_method,
        density=density,
    )
    state_dict = peft_model.state_dict()
    for k, v in state_dict.items():
        if "lora_" in k and not v.is_contiguous():
            state_dict[k] = v.contiguous()
    peft_model.load_state_dict(state_dict, strict=False)

    if profiler:
        profiler.record_step(f"peft_merge_internal_end_{merging_method}_{density}")

    peft_model.set_adapter(f"{merging_method}{suffix}")
    return peft_model, {"content": {"flops": get_merge_flops(merging_method), "type": f"merging_{merging_method}{suffix}"}, "type": "flops"}


def evaluate(model_config: ModelConfig, dataset, validation_method="rouge", profiler: NvidiaProfiler = None):
    model = model_config.get_model()
    tokenizer = model_config.get_tokenizer()

    if profiler:
        profiler.record_step(f"evaluate_{validation_method}_start")
    score, flops = evaluate_by_perplexity(model, tokenizer, dataset, model_type=ModelType.LORA, profiler=profiler)
    result = score, flops

    if profiler:
        profiler.record_step(f"evaluate_{validation_method}_end")

    return result


def default_l1_regularization(weights):
    """
    Get the L1 regularization term for the weights (same as LoRAHub)
    """
    sum_of_squares = sum([abs(x) for x in weights]) / len(weights)
    return 0.05 * sum_of_squares


def test_weights(args, model_config, profiler, validation_dataset, validation_method, weights, merging_method, density):
    flop_list = []
    args.weights = weights
    _, flops = peft_merge(model_config, profiler, args, merging_method, density)
    flop_list.append(flops)
    score, flops = evaluate(model_config, validation_dataset, validation_method, profiler)
    flop_list.append(flops)
    print(f"Evaluating {merging_method} with weights {weights} and density {density}: score = {score}")
    model_config.reset_to_base_model()
    return score, flop_list


def test_weights_with_regularization(args, model_config, profiler, validation_dataset, validation_method, weights, merging_method, density, get_regular=default_l1_regularization):
    """
    Test weights with regularization (LoRAHub-style)
    """
    flop_list = []

    # Convert weights for PEFT (since PEFT uses sqrt internally, we might need to square them)
    # This depends on how PEFT internally handles the weights vs raw LoRA matrix multiplication
    peft_weights = weights  # Start with raw weights, adjust if needed based on testing

    args.weights = peft_weights
    _, flops = peft_merge(model_config, profiler, args, merging_method, density)
    flop_list.append(flops)

    # Get the loss/score
    score, flops = evaluate(model_config, validation_dataset, validation_method, profiler)
    flop_list.append(flops)

    # Add regularization term (same as LoRAHub)
    regularization_term = get_regular(weights)
    total_loss = score + regularization_term

    print(f"Evaluating {merging_method} with weights {weights} and density {density}: score = {score}, regularization = {regularization_term}, total = {total_loss}")
    model_config.reset_to_base_model()
    return total_loss, flop_list


def grid_search_peft_merge(
    model_config: ModelConfig,
    profiler: NvidiaProfiler,
    args: MergingArguments,
    merging_method: MergeMethod,
    validation_dataset=None,
    validation_method="rouge",
    density: float = 0.9
):
    best_weights = None
    best_score = float('-inf')
    scores = {}
    flop_list = []

    # Get number of adapters
    num_adapters = len(args.source_adapter_names)
    print(f"Starting grid search for {merging_method} with {num_adapters} adapters, weights in range {args.weight_grid_bounds} and step {args.weight_grid_step}")

    if profiler:
        profiler.record_step(f"grid_search_start_{merging_method}_{density}")

    # Generate all possible weight combinations for n adapters
    weight_values = np.arange(args.weight_grid_bounds[0], args.weight_grid_bounds[1], args.weight_grid_step)
    weight_combinations = list(product(weight_values, repeat=num_adapters))

    for weight_combo in weight_combinations:
        weights = [round(float(w), 4) for w in weight_combo]

        # Skip if all weights are zero
        if sum(weights) == 0:
            continue

        if profiler:
            weights_str = str(weights).replace(",", "_").replace("[", "").replace("]", "").replace(" ", "")
            profiler.record_step(f"grid_search_test_weights_{weights_str}_start")

        score, flops = test_weights(args, model_config, profiler, validation_dataset, validation_method, weights, merging_method, density)
        flop_list.extend(flops)

        if profiler:
            profiler.record_step(f"grid_search_test_weights_{weights_str}_end")

        # Create a key for the scores dictionary
        weights_key = "_".join([str(w) for w in weights])
        scores[weights_key] = score

        if -score > best_score:
            print(f"found new best: {score}, prev best: {best_score}")
            best_score = -score
            best_weights = list(weights)

    if profiler:
        profiler.record_step(f"grid_search_end_{merging_method}_{density}")

    args.weights = best_weights
    best_model, flops = peft_merge(model_config, profiler, args, merging_method, density)
    flop_list.append(flops)
    return best_model, best_weights, scores, flop_list


def bo_search_peft_merge(
    model_config: ModelConfig,
    profiler: NvidiaProfiler,
    args: MergingArguments,
    merging_method: MergeMethod,
    validation_dataset=None,
    validation_method="rouge",
    density: float = 0.9
):
    flop_list = []
    num_adapters = len(args.source_adapter_names)

    print(f"Starting Bayesian optimization for {merging_method} with {num_adapters} adapters")

    def black_box(**kwargs):
        # Extract weights from keyword arguments
        weights = [kwargs[f'w{i}'] for i in range(num_adapters)]

        if profiler:
            weights_str = str(weights).replace(",", "_").replace("[", "").replace("]", "").replace(" ", "")
            profiler.record_step(f"bo_search_test_weights_{weights_str}_start")

        score, flops = test_weights(args, model_config, profiler, validation_dataset, validation_method, weights, merging_method, density)
        flop_list.extend(flops)

        if profiler:
            profiler.record_step(f"bo_search_test_weights_{weights_str}_end")

        if validation_method == "rouge" or validation_method == "mc":
            return score
        elif validation_method == "perplexity":
            return -score

    # Create parameter bounds dynamically
    pbounds = {f'w{i}': (-1.5, 1.5) for i in range(num_adapters)}

    optimizer = BayesianOptimization(
        f=black_box,
        pbounds=pbounds,
        random_state=1,
        verbose=2,
    )

    if profiler:
        profiler.record_step(f"bo_search_start_{merging_method}_{density}")

    init_points = 20
    n_iter = 25

    optimizer.maximize(init_points=init_points, n_iter=n_iter)

    if profiler:
        profiler.record_step(f"bo_search_end_{merging_method}_{density}")

    print(optimizer.max)

    scores = {}
    for res in optimizer.res:
        weights = [res['params'][f'w{i}'] for i in range(num_adapters)]
        target = res['target']

        if validation_method == "rouge" or validation_method == "mc":
            scores["_".join([str(round(w, 4)) for w in weights])] = target
        elif validation_method == "perplexity":
            scores["_".join([str(round(w, 4)) for w in weights])] = -target

    best_weights = [optimizer.max['params'][f'w{i}'] for i in range(num_adapters)]
    args.weights = best_weights
    best_model, flops = peft_merge(model_config, profiler, args, merging_method, density)
    flop_list.append(flops)
    return best_model, best_weights, scores, flop_list


def ng_search_peft_merge(
    model_config: ModelConfig,
    profiler: NvidiaProfiler,
    args: MergingArguments,
    merging_method: MergeMethod,
    validation_dataset=None,
    validation_method="rouge",
    density: float = 0.9,
    max_inference_step: int = 25,
    get_regular=default_l1_regularization,
    batch_size=None
):
    """
    LoRAHub-style nevergrad optimization for PEFT merging
    """
    flop_list = []
    num_adapters = len(args.source_adapter_names)
    scores = {}

    print(f"Starting LoRAHub-style Nevergrad optimization for {merging_method} with {num_adapters} adapters")

    def objective_function(weights):
        """Objective function that Nevergrad will minimize (same approach as LoRAHub)"""
        weights_list = weights.tolist() if hasattr(weights, 'tolist') else list(weights)

        # Use raw weights (no transformation like the old version)
        # LoRAHub uses weights directly without squaring

        if profiler:
            weights_str = str(weights_list).replace(",", "_").replace("[", "").replace("]", "").replace(" ", "")
            profiler.record_step(f"ng_search_test_weights_{weights_str}_start")

        # Use the regularized version (like LoRAHub)
        total_loss, flops = test_weights_with_regularization(
            args, model_config, profiler, validation_dataset, validation_method,
            weights_list, merging_method, density, get_regular
        )
        flop_list.extend(flops)

        if profiler:
            profiler.record_step(f"ng_search_test_weights_{weights_str}_end")

        weights_key = "_".join([str(round(w, 4)) for w in weights_list])
        scores[weights_key] = total_loss

        # LoRAHub minimizes loss + regularization, so we return the total_loss directly
        return total_loss

    # Same parameter space as LoRAHub
    instrum = ng.p.Array(
        init=[0] * num_adapters,
        upper=[1.5] * num_adapters,
        lower=[-1.5] * num_adapters,
    )

    optimizer = ng.optimizers.NGOpt(parametrization=instrum, budget=max_inference_step)

    if profiler:
        profiler.record_step(f"ng_search_start_{merging_method}_{density}")

    print(f"> Begin to perform gradient-free optimization with budget {max_inference_step}...")

    recommendation = optimizer.minimize(objective_function, verbosity=1)

    if profiler:
        profiler.record_step(f"ng_search_end_{merging_method}_{density}")

    best_weights = recommendation.value.tolist() if hasattr(recommendation.value, 'tolist') else list(recommendation.value)

    print(f"Best weights found: {best_weights}")

    args.weights = best_weights
    best_model, flops = peft_merge(model_config, profiler, args, merging_method, density)
    flop_list.append(flops)

    return best_model, best_weights, scores, flop_list


def hyperparameter_search_peft_merge(
    model_config: ModelConfig,
    profiler: NvidiaProfiler,
    args: MergingArguments,
    merging_method: str,
    hyperparameter_search: str,
    validation_dataset=None,
    validation_method="rouge",
    density: float = 0.9
):
    if hyperparameter_search == "grid":
        return grid_search_peft_merge(model_config, profiler, args, merging_method, validation_dataset=validation_dataset, validation_method=validation_method, density=density)
    elif hyperparameter_search == "bo":
        return bo_search_peft_merge(model_config, profiler, args, merging_method, validation_dataset=validation_dataset, validation_method=validation_method, density=density)
    elif hyperparameter_search == "ng":
        return ng_search_peft_merge(model_config, profiler, args, merging_method, validation_dataset=validation_dataset, validation_method=validation_method, density=density)
    else:
        raise ValueError(f"Unknown hyperparameter_search method: {hyperparameter_search}")
