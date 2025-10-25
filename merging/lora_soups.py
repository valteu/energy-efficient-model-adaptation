import argparse
import json
import torch
from transformers import TrainingArguments
from peft.tuners.lora.layer import Linear

from tp_helper import prepare_datasets, get_merged_adapter_path
from tp_helper.experiments import Scenario, get_adapters_datasets, test_scenario
from tp_helper.models import ModelConfig
from tp_helper.flops import ModelType
from merging.modules.lora import LoraSoupsLayer
from training import DataCollator, Trainer, PerplexityCallback, TrainerCallback
from benchmark.profiler import NvidiaProfiler


class PrintSummarizedWeightsCallback(TrainerCallback):

    def on_step_end(self):
        if self.state.step % self.args.eval_steps == 0:
            summarized_weights = summarize_soups_weights(self.model)
            print(f"Summarized soups weights: {summarized_weights}")
            self.state.add_event_log("summarized_weights", summarized_weights)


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


def print_soup_weights(model):
    for n, m in model.named_modules():
        if isinstance(m, LoraSoupsLayer):
            print(f"Soups weights for {n}:")
            if hasattr(m, 'soups_alphas'):
                print(f"  Alpha weights: {[v for v in m.soups_alphas.values()]}")
            if hasattr(m, 'soups_alphas_A'):
                print(f"  VeRA A weights: {[v for v in m.soups_alphas_A.values()]}")
            if hasattr(m, 'soups_alphas_B'):
                print(f"  VeRA B weights: {[v for v in m.soups_alphas_B.values()]}")


def print_grads(model):
    for n, m in model.named_parameters():
        if hasattr(m, 'requires_grad') and m.requires_grad:
            print(f"Gradients active for {n}")
            print(f"Gradients: {m.grad}")


def get_training_arguments(output_path):
    return TrainingArguments(
        output_dir=output_path,
        save_strategy="epoch",
        per_device_train_batch_size=4,
        num_train_epochs=3,
        logging_strategy="steps",
        logging_steps=80,
        eval_strategy="steps",
        eval_steps=25,
        gradient_accumulation_steps=4,
    )


def get_trainable_weights(model):
    trainable_weights = 0
    for n, p in model.named_parameters():
        if hasattr(p, 'requires_grad') and p.requires_grad:
            if len(p.shape) > 1:
                trainable_weights += p.shape[0] * p.shape[1]
            else:
                trainable_weights += p.shape[0]
    return trainable_weights


def summarize_soups_weights(model):
    soups_weights = {}
    for n, m in model.named_modules():
        if isinstance(m, LoraSoupsLayer):
            if hasattr(m, 'soups_alphas'):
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


def soups_merge(model_config, adapters, merging_method, name, dataset, learning_rate, epochs, extra_weights, profiler=None):
    model = prepare_soups_model(model_config, adapters, merging_method, name, extra_weights)
    tokenizer = model_config.get_tokenizer()
    collator = DataCollator(tokenizer)
    train_dataset, eval_dataset = prepare_datasets(dataset, "qa_validation", tokenizer)

    callbacks = [PerplexityCallback(), PrintSummarizedWeightsCallback()]

    training_args = get_training_arguments(get_merged_adapter_path() / name)
    training_args.learning_rate = learning_rate
    training_args.num_train_epochs = epochs

    model_type_map = {
        "one": ModelType.SOUPS_ONE,
        "vera": ModelType.SOUPS_VERA,
        "veraA": ModelType.SOUPS_VERA_A,
        "veraB": ModelType.SOUPS_VERA_B,
    }

    trainer = Trainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        validation_dataset=eval_dataset,
        tokenizer=tokenizer,
        collator=collator,
        callbacks=callbacks,
        verbose=True,
        cache_dir=(get_merged_adapter_path() / name),
        model_type=model_type_map.get(extra_weights, ModelType.SOUPS_ONE),
        treat_eval_steps_as_percentage=True,
        profiler=profiler
    )
    trainable_weights = get_trainable_weights(model)
    print(f"Number trainable weights: {trainable_weights}")
    summarized_weights = summarize_soups_weights(model)
    print(f"Summarized soups weights: {summarized_weights}")

    trainer.train()
    print(summarize_soups_weights(model))

    with open(get_merged_adapter_path() / name / "events.json", "w") as f:
        json.dump(trainer.state.logs, f, indent=4)


def run(scenario, learning_rate, epochs, extra_weights):
    adapters, dataset = get_adapters_datasets(args.scenario)
    model_config = ModelConfig()
    model_config.load_best_adapter_checkpoint("qa_piqa_lora_v1")
    name = f"{extra_weights}_soups_{scenario}".replace("/", "_").replace(".", "_").replace("one", "lora")
    name += f"_lr{learning_rate}" if learning_rate != 2e-5 else ""
    name += f"_ep{epochs}" if epochs != 3 else ""
    (get_merged_adapter_path() / name).mkdir(parents=True, exist_ok=True)
    profiler_cache_path = get_merged_adapter_path() / name / "profiler_cache.json"
    with NvidiaProfiler(interval=1000, cache_file=str(profiler_cache_path), force_cache=True) as profiler:
        profiler.record_step("merging_start")
        soups_merge(model_config, adapters, "cat", name, dataset, learning_rate, epochs, extra_weights, profiler=profiler)
        profiler.record_step("merging_end")

    tmp_prof = NvidiaProfiler.from_cache(cache_file=profiler_cache_path)
    total_energy = tmp_prof.get_total_energy(record_steps=["merging_start"])
    train_energy = tmp_prof.get_total_energy(record_steps=["merging_start", "train_step_start", "train_step_end"])
    eval_energy = tmp_prof.get_total_energy(record_steps=["evaluate_perplexity_batch_start", "evaluate_perplexity_batch_end"])
    result = test_scenario(scenario, model_config.model, model_config.tokenizer)
    res = {
        "results": result,
        "energy": {
            "total": total_energy,
            "train": train_energy,
            "eval": eval_energy
        },
        "train_energy": train_energy,
        "eval_energy": eval_energy,
        "extra_weights": extra_weights,
        "learning_rate": learning_rate,
        "adapters": adapters,
        "dataset": dataset,
        "scenario": scenario,
    }
    with open(get_merged_adapter_path() / name / "results.json", "w") as f:
        json.dump(res, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run soups merging with specified parameters.")
    parser.add_argument("--dataset", type=str, help="Path to the dataset.")
    parser.add_argument("--learning-rate", type=float, default=5e-4, help="Learning rate for training.")
    parser.add_argument("--epochs", type=int, default=3, help="Num training epochs.")
    parser.add_argument("--extra-weights", type=str, default="one", choices=["one", "vera", "veraA", "veraB"], help="Type of extra weights to use")
    parser.add_argument("--scenario", type=str, choices=list(Scenario), required=True, help="Predefined scenario to use.")
    args = parser.parse_args()
    run(args.scenario, args.learning_rate, args.epochs, args.extra_weights)
