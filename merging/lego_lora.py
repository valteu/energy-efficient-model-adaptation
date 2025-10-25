import json
import random
import re

import numpy as np
import torch
import nevergrad as ng

from tp_helper import get_dataset, get_merged_adapter_path, ModelConfig
from tp_helper.experiments import Scenario, get_adapters_datasets, test_scenario
from tp_helper.flops import ModelType
from evaluation import evaluate_by_perplexity
from merging.adapter_operations import extract_lora_state_dict, scale_adapter_params, randomize_adapter_parameters, rescale_adapter_inf_norm, normalize_AB
from benchmark.profiler import NvidiaProfiler


def _kmeans_torch(X, k, max_iters=30, tol=1e-4, seed=0, device='cpu'):
    assert X.dim() == 2
    N, D = X.shape
    if N <= k:
        centroids = torch.zeros((k, D), dtype=X.dtype, device=X.device)
        centroids[:N] = X.clone()
        if N < k:
            for i in range(N, k):
                centroids[i] = X[random.randrange(0, N)].clone()
        return centroids

    torch.manual_seed(seed)
    perm = torch.randperm(N)
    centroids = X[perm[:k]].clone()

    for it in range(max_iters):
        dists = (X.unsqueeze(1) - centroids.unsqueeze(0)).pow(2).sum(dim=2)
        labels = torch.argmin(dists, dim=1)
        new_centroids = torch.zeros_like(centroids)
        counts = torch.zeros(k, device=X.device)
        for idx in range(k):
            mask = (labels == idx)
            cnt = mask.sum().item()
            if cnt == 0:
                new_centroids[idx] = X[random.randrange(0, N)]
                counts[idx] = 1.0
            else:
                new_centroids[idx] = X[mask].mean(dim=0)
                counts[idx] = cnt
        shift = (centroids - new_centroids).norm(p=2, dim=1).max().item()
        centroids = new_centroids
        if shift <= tol:
            break
    return centroids


def parse_lora_key(key: str):
    m = re.match(r'(?P<prefix>.+?)\.lora_(?P<kind>A|B|down|up)(?:\.[^.]+)?(?:\.weight)?$', key)
    if m:
        return m.group('prefix'), m.group('kind')
    m2 = re.match(r'(?P<prefix>.+?)\.(?P<kind>A|B)(?:\.weight)?$', key)
    if m2:
        return m2.group('prefix'), m2.group('kind')
    return None, None


def _make_adapter_param_name(base_prefix: str, kind: str, target_adapter_name: str):
    """
    Build a param name using canonical pattern:
      <base_prefix>.lora_{kind}.{target_adapter_name}.weight
    kind should be 'A' or 'B' (or 'down'/'up' if needed; we prefer canonical A/B).
    """
    return f"{base_prefix}.lora_{kind}.{target_adapter_name}.weight"


def lego_merge(model_config: ModelConfig, adapters: list, weights: list, name: str, target_rank: int = 16, random_adapters=False):
    """
    Merge adapters into a single adapter called `name`.
    - Applies merged adapter into model_config.model (non-strict), converting tensors to model device/dtype.
    Returns merged_state_dict_converted which is the dict converted to model device/dtype (ready to be loaded).
    """
    device = 'cpu'
    per_adapter_states = {}
    for i, (adapter, weight) in enumerate(zip(adapters, weights)):
        model_config.load_best_adapter_checkpoint(adapter)
        if random_adapters:
            adapter_random = randomize_adapter_parameters(model_config, adapter, seed=42 + i)
            model_config.model.load_state_dict(adapter_random, strict=False)
        _ = scale_adapter_params(model_config.model, adapter, weight)
        sd = extract_lora_state_dict(model_config.model)
        per_adapter_states[adapter] = sd

    layer_bases = {}
    for adapter, sd in per_adapter_states.items():
        for full_name, tensor in sd.items():
            prefix, kind = parse_lora_key(full_name)
            if prefix is None:
                continue
            base = prefix
            if base not in layer_bases:
                layer_bases[base] = {}
            if adapter not in layer_bases[base]:
                layer_bases[base][adapter] = {'A': None, 'B': None, 'A_name': None, 'B_name': None}
            if kind in ('A', 'down'):
                layer_bases[base][adapter]['A'] = tensor.clone()
                layer_bases[base][adapter]['A_name'] = full_name
            elif kind in ('B', 'up'):
                layer_bases[base][adapter]['B'] = tensor.clone()
                layer_bases[base][adapter]['B_name'] = full_name

    merged_state_dict_raw = {}
    for base, adapter_map in layer_bases.items():
        pieces = []
        in_dim = out_dim = None

        for adapter, pair in adapter_map.items():
            A = pair.get('A')
            B = pair.get('B')
            if A is None or B is None:
                continue
            try:
                A_c, B_c, in_d, out_d, r = normalize_AB(A, B)
            except Exception as e:
                print(f"Skipping base {base} adapter {adapter} due to shape error: {e}")
                continue

            if in_dim is None:
                in_dim, out_dim = in_d, out_d
            else:
                if in_dim != in_d or out_dim != out_d:
                    print(f"Warning: shape mismatch for base {base} adapter {adapter}, skipping")
                    continue

            for j in range(r):
                B_col = B_c[:, j].reshape(-1)
                A_row = A_c[j, :].reshape(-1)
                vec = torch.cat([B_col, A_row])
                pieces.append(vec)

        if len(pieces) == 0:
            continue

        X = torch.stack(pieces, dim=0).to(device)
        k = target_rank
        centroids = _kmeans_torch(X, k, max_iters=50, device=device, seed=42)

        D = centroids.shape[1]
        assert in_dim is not None and out_dim is not None and (in_dim + out_dim) == D
        B_new = torch.zeros((out_dim, k), dtype=centroids.dtype)
        A_new = torch.zeros((k, in_dim), dtype=centroids.dtype)
        for idx in range(k):
            c = centroids[idx]
            B_new[:, idx] = c[:out_dim]
            A_new[idx, :] = c[out_dim:]

        a_name = _make_adapter_param_name(base, "A", name)
        b_name = _make_adapter_param_name(base, "B", name)

        template_pair = next(iter(adapter_map.values()))
        try:
            origA = template_pair.get('A')
            origB = template_pair.get('B')
            if origA is not None and origB is not None:
                if origA.shape[0] == in_dim and origA.shape[1] == A_new.shape[0]:
                    A_to_save = A_new.transpose(0, 1).contiguous()
                else:
                    A_to_save = A_new.clone()
                if origB.shape[0] == out_dim and origB.shape[1] == B_new.shape[1]:
                    B_to_save = B_new.clone()
                else:
                    B_to_save = B_new.transpose(0, 1).contiguous()
            else:
                A_to_save = A_new.clone()
                B_to_save = B_new.clone()
        except Exception:
            A_to_save = A_new.clone()
            B_to_save = B_new.clone()

        merged_state_dict_raw[a_name] = A_to_save.cpu()
        merged_state_dict_raw[b_name] = B_to_save.cpu()

    merged_state_dict_converted = {}
    try:
        model = model_config.model
        model_param = next(model.parameters())
        model_device = model_param.device
        model_dtype = model_param.dtype

        for k, v in merged_state_dict_raw.items():
            merged_state_dict_converted[k] = v.to(device=model_device, dtype=model_dtype)

        model.load_state_dict(merged_state_dict_converted, strict=False)
        print("Applied merged adapter weights to model (in-memory, strict=False).")
    except Exception as e:
        print("Could not apply merged state dict to model automatically:", e)
        print("You can later load and apply it manually with:")
        print("  sd = torch.load('path/to/merged_adapter.pt'); model.load_state_dict(sd, strict=False)")

    return merged_state_dict_converted


def default_l1_regularization(weights):
    """
    Get the L1 regularization term for the weights (same as LoRAHub)
    """
    sum_of_squares = sum([abs(x) for x in weights]) / len(weights)
    return 0.05 * sum_of_squares


def test_lego_weights(
    model_config,
    profiler,
    adapters,
    dataset,
    validation_method,
    weights,
    name,
    target_rank=16,
    random_adapters=False
):
    """
    Test LEGO weights without regularization
    """
    flop_list = []

    merged_state_dict = lego_merge(
        model_config,
        adapters,
        weights,
        name,
        target_rank=target_rank,
        random_adapters=random_adapters
    )

    # Evaluate the merged model
    model = model_config.get_model()
    tokenizer = model_config.get_tokenizer()
    score, flops = evaluate_by_perplexity(model, tokenizer, dataset, model_type=ModelType.LORA, profiler=profiler)

    print(f"Evaluating LEGO with weights {weights}: score = {score}")
    model_config.reset_to_base_model()
    return score, flop_list


def test_lego_weights_with_regularization(
    model_config,
    profiler,
    adapters,
    dataset,
    validation_method,
    weights,
    name,
    target_rank=16,
    random_adapters=False,
    get_regular=default_l1_regularization
):
    """
    Test LEGO weights with regularization (LoRAHub-style)
    """
    flop_list = []

    merged_state_dict = lego_merge(
        model_config,
        adapters,
        weights,
        name,
        target_rank=target_rank,
        random_adapters=random_adapters
    )

    # Evaluate the merged model
    model = model_config.get_model()
    tokenizer = model_config.get_tokenizer()
    score, flops = evaluate_by_perplexity(model, tokenizer, dataset, model_type=ModelType.LORA, profiler=profiler)
    # Add regularization term (same as LoRAHub)
    regularization_term = get_regular(weights)
    total_loss = score + regularization_term

    print(f"Evaluating LEGO with weights {weights}: score = {score}, regularization = {regularization_term}, total = {total_loss}")
    model_config.reset_to_base_model()
    return total_loss, flop_list


def ng_search_lego_merge(
    model_config: ModelConfig,
    profiler: NvidiaProfiler,
    adapters: list,
    dataset=None,
    validation_method="rouge",
    name: str = "lego_ng_optimized",
    target_rank: int = 16,
    random_adapters: bool = False,
    max_inference_step: int = 25,
    get_regular=default_l1_regularization,
    batch_size=None
):
    """
    LoRAHub-style nevergrad optimization for LEGO LoRA merging
    """
    flop_list = []
    num_adapters = len(adapters)
    scores = {}

    print(f"Starting LoRAHub-style Nevergrad optimization for LEGO with {num_adapters} adapters")

    def objective_function(weights):
        """Objective function that Nevergrad will minimize (same approach as LoRAHub)"""
        weights_list = weights.tolist() if hasattr(weights, 'tolist') else list(weights)

        # Use raw weights directly (no transformation like the old version)
        # LoRAHub uses weights directly without squaring

        if profiler:
            weights_str = str(weights_list).replace(",", "_").replace("[", "").replace("]", "").replace(" ", "")
            profiler.record_step(f"ng_search_lego_weights_{weights_str}_start")

        # Use the regularized version (like LoRAHub)
        total_loss, flops = test_lego_weights_with_regularization(
            model_config, profiler, adapters, dataset, validation_method,
            weights_list, name, target_rank, random_adapters, get_regular
        )

        if profiler:
            profiler.record_step(f"ng_search_lego_weights_{weights_str}_end")

        weights_key = "_".join([str(round(w, 4)) for w in weights_list])
        scores[weights_key] = total_loss

        # LoRAHub minimizes loss + regularization, so we return the total_loss directly
        return total_loss

    # Same parameter space as LoRAHub (-1.5 to 1.5)
    instrum = ng.p.Array(
        init=[0] * num_adapters,
        upper=[1.5] * num_adapters,
        lower=[-1.5] * num_adapters,
    )

    optimizer = ng.optimizers.NGOpt(parametrization=instrum, budget=max_inference_step)

    if profiler:
        profiler.record_step(f"ng_search_lego_start_{name}")

    print(f"> Begin to perform gradient-free optimization with budget {max_inference_step}...")

    recommendation = optimizer.minimize(objective_function, verbosity=1)

    if profiler:
        profiler.record_step(f"ng_search_lego_end_{name}")

    best_weights = recommendation.value.tolist() if hasattr(recommendation.value, 'tolist') else list(recommendation.value)

    print(f"Best weights found: {best_weights}")

    # Perform final merge with best weights
    best_merged_state_dict = lego_merge(
        model_config,
        adapters,
        best_weights,
        name,
        target_rank=target_rank,
        random_adapters=random_adapters
    )

    return model_config.get_model(), best_weights, scores, flop_list, best_merged_state_dict


def hyperparameter_search_lego_merge(
    model_config: ModelConfig,
    profiler: NvidiaProfiler,
    adapters: list,
    hyperparameter_search: str,
    dataset=None,
    validation_method="rouge",
    name: str = "lego_optimized",
    target_rank: int = 16,
    random_adapters: bool = False
):
    """
    Hyperparameter search dispatcher for LEGO LoRA merging
    """
    if hyperparameter_search == "ng":
        return ng_search_lego_merge(
            model_config, profiler, adapters, dataset=dataset,
            validation_method=validation_method, name=name,
            target_rank=target_rank, random_adapters=random_adapters
        )
    else:
        raise ValueError(f"Unknown hyperparameter_search method: {hyperparameter_search}")


def run(adapters, name="lego_test", dataset_name="../merged/balanced/balanced_merged_qa_mmlu_college_computer_science_qa_mmlu_elementary_mathematics", weights=[1.0, 1.0]):
    model_config = ModelConfig()

    (get_merged_adapter_path() / name).mkdir(parents=True, exist_ok=True)
    merged_converted = lego_merge(model_config, adapters, weights=weights, name="lego_base", target_rank=16)

    model_config.load_best_adapter_checkpoint("qa_piqa_lora_v1", name="lego_base")
    model_config.model.load_state_dict(merged_converted, strict=False)
    model_config.model.set_adapter("lego_base")
    model_config.model.save_pretrained(get_merged_adapter_path() / name)

    return {
        'adapters': adapters,
        'weights': weights,
        'method': 'run',
        'model_config': model_config,
        'model': model_config.model,
        'tokenizer': model_config.get_tokenizer()
    }


def run_with_optimization(
    adapters,
    name="lego_test",
    dataset_name="../merged/balanced/balanced_merged_qa_mmlu_college_computer_science_qa_mmlu_elementary_mathematics",
    weights=None,
    optimization_method="none",
    target_rank=16,
    random_adapters=False,
    profiler=None
):
    """
    Enhanced run function that supports nevergrad optimization
    """
    model_config = ModelConfig()

    if weights is None:
        weights = [1.0] * len(adapters)

    (get_merged_adapter_path() / name).mkdir(parents=True, exist_ok=True)

    if optimization_method == "ng":
        # Load dataset for optimization
        if dataset_name:
            dataset = get_dataset(dataset_name)["qa_validation"]
        else:
            print("No dataset provided for optimization, using empty dataset")

        # Perform nevergrad optimization
        best_model, best_weights, scores, flop_list, merged_state_dict = ng_search_lego_merge(
            model_config=model_config,
            profiler=profiler,
            adapters=adapters,
            dataset=dataset,
            validation_method="rouge",
            name="lego_base",
            target_rank=target_rank,
            random_adapters=random_adapters
        )

        # Save the optimized adapter
        model_config.load_best_adapter_checkpoint("qa_piqa_lora_v1", name="lego_base")
        model_config.model.load_state_dict(merged_state_dict, strict=False)
        model_config.model.set_adapter("lego_base")
        model_config.model.save_pretrained(get_merged_adapter_path() / name)

        return {
            'adapters': adapters,
            'weights': best_weights,
            'method': 'ng_optimization',
            'model_config': model_config,
            'model': model_config.model,
            'tokenizer': model_config.get_tokenizer(),
            'optimization_scores': scores,
            'flops': flop_list
        }
    else:
        # Original run function behavior
        merged_converted = lego_merge(model_config, adapters, weights=weights, name="lego_base", target_rank=target_rank, random_adapters=random_adapters)

        model_config.load_best_adapter_checkpoint("qa_piqa_lora_v1", name="lego_base")
        model_config.model.load_state_dict(merged_converted, strict=False)
        model_config.model.set_adapter("lego_base")
        model_config.model.save_pretrained(get_merged_adapter_path() / name)

        return {
            'adapters': adapters,
            'weights': weights,
            'method': 'standard',
            'model_config': model_config,
            'model': model_config.model,
            'tokenizer': model_config.get_tokenizer()
        }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="LEGO LoRA Adapter Merging and Optimization")
    parser.add_argument('--scenario', type=str, choices=list(Scenario), help="Predefined scenario to use", required=True)
    parser.add_argument('--optimization-method', type=str, choices=['grid', 'bo', 'ng', "none"], default="none", help="Optimization method to use")
    args = parser.parse_args()

    adapters, dataset = get_adapters_datasets(args.scenario)

    # Set up profiler cache path
    output_base = get_merged_adapter_path()
    if args.optimization_method == 'grid':
        method_name = "lego_grid_" + args.scenario
    elif args.optimization_method == 'bo':
        method_name = "lego_bo_" + args.scenario
    elif args.optimization_method == 'ng':
        method_name = "lego_ng_" + args.scenario
    else:
        method_name = "lego_" + args.scenario

    profiler_cache_path = output_base / method_name / "profiler_cache.csv"
    profiler_cache_path.parent.mkdir(parents=True, exist_ok=True)

    # Wrap merging operations with energy profiling
    with NvidiaProfiler(
        interval=100,
        cache_file=profiler_cache_path,
        force_cache=True,
    ) as profiler:

        n_adapters = len(adapters)

        def _scale_range_for_premerge(arr_or_tuple, n):
            if isinstance(arr_or_tuple, (list, tuple, np.ndarray)):
                arr = np.array(arr_or_tuple, dtype=float)
                return arr * n
            raise ValueError("Unsupported range type")

        def _scale_bounds_for_premerge(bounds_tuple, n):
            low, high = bounds_tuple
            return (low * n, high * n)

        profiler.record_step("merging_start")
        if args.optimization_method == 'ng':
            # Implement nevergrad based search optimization
            results = run_with_optimization(
                adapters,
                name=method_name,
                dataset_name=dataset,
                weights=[1.0] * n_adapters,
                optimization_method="ng",
                profiler=profiler
            )
        else:
            results = run_with_optimization(
                adapters,
                name=method_name,
                dataset_name=dataset,
                weights=[1.0] * n_adapters,
                optimization_method="none",
                profiler=profiler
            )

        profiler.record_step("merging_end")

    tmp_prof = NvidiaProfiler.from_cache(cache_file=profiler_cache_path)
    total_energy = tmp_prof.get_total_energy(record_steps=["merging_start"])

    results['energy_consumption'] = {
        'energy': total_energy,
        'profiler_cache_path': str(profiler_cache_path),
        'energy_measurement_steps': ["merging_start"]
    }
    results['scenario'] = args.scenario

    # Now we can properly access model and tokenizer from results
    model = results.pop('model')
    tokenizer = results['tokenizer']
    results["accuracy"] = test_scenario(args.scenario, model, tokenizer)
    print(f"Scenario {args.scenario} accuracy: {results['accuracy']}")

    output_path = output_base / method_name
    output_path.mkdir(parents=True, exist_ok=True)

    results_to_save = {k: v for k, v in results.items()
                       if k not in ['model_config', 'model', 'tokenizer']}

    print(f"saving results to {output_path / 'final_summary_with_energy.json'}: {results_to_save}")
    with open(output_path / "final_summary_with_energy.json", 'w') as f:
        json.dump(results_to_save, f, indent=2)

    print("Energy Profiling Results:")
    print(f"Total Energy Consumption: {total_energy:.4f} Joules")
    print(f"Results and energy profile saved to: {output_path}")
    print(f"Energy cache file: {profiler_cache_path}")
    print(f"Accuracy results: {results['accuracy']}")
