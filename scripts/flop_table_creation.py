import random

import pandas as pd
import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig

from benchmark.profiler import TorchProfiler
from tp_helper import ModelConfig, get_adapter_pool_path, fix_permissions


def _prepare_model_config_with_lora():
    model_config = ModelConfig()
    model = model_config.get_model()

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "k_proj",
            "q_proj",
            "gate_proj",
            "up_proj",
            "o_proj",
            "v_proj",
            "down_proj"
        ],
        bias="none",
        use_rslora=True,
        task_type="CAUSAL_LM",
        lora_dropout=0.1,
    )

    model.add_adapter(lora_config)
    model.train()

    return model_config


def create_tokenized_batch(max_sequence_length: int, batch_size: int, model_config: ModelConfig):
    model = model_config.get_model()
    tokenizer = model_config.get_tokenizer()
    device = model.device

    vocab_ids = list(tokenizer.get_vocab().values())
    batch_token_ids = [
        [random.choice(vocab_ids) for _ in range(max_sequence_length)]
        for _ in range(batch_size)
    ]

    input_ids = torch.tensor(batch_token_ids).to(device)
    attention_mask = (input_ids != tokenizer.pad_token_id).long()
    labels = input_ids.clone()

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


def create_generation_flops_table(batch_sizes: list, input_sequence_lengths: list, output_sequence_lengths: list):
    model_config = _prepare_model_config_with_lora()
    output_path = get_adapter_pool_path() / f"generation_flops_table_bs_{batch_sizes[0]}_nt_{output_sequence_lengths[0]}.csv"

    write_header = not output_path.exists()

    for input_sequence_length in input_sequence_lengths:
        for output_sequence_length in output_sequence_lengths:
            for batch_size in batch_sizes:
                inputs = create_tokenized_batch(input_sequence_length, batch_size, model_config)
                results = measure_generation_flops_of_batch(model_config.get_model(), inputs, output_sequence_length)

                row_df = pd.DataFrame([{
                    "batch_size": batch_size,
                    "input_sequence_length": input_sequence_length,
                    "output_sequence_length": output_sequence_length,
                    "generation_flops": results
                }])

                row_df.to_csv(output_path, mode='a', header=write_header, index=False)
                write_header = False


def create_train_flops_table(batch_sizes: list, sequence_lengths: list):
    model_config = _prepare_model_config_with_lora()
    output_path = get_adapter_pool_path() / "train_flops_table.csv"

    write_header = not output_path.exists()

    for sequence_length in sequence_lengths:
        for batch_size in batch_sizes:
            inputs = create_tokenized_batch(sequence_length, batch_size, model_config)
            results = measure_train_flops_of_batch(model_config.get_model(), inputs)

            row_df = pd.DataFrame([{
                "batch_size": batch_size,
                "sequence_length": sequence_length,
                "forward_flops": results[0],
                "backward_flops": results[1]
            }])
            
            row_df.to_csv(output_path, mode='a', header=write_header, index=False)
            write_header = False


def measure_train_flops_of_batch(model: AutoModelForCausalLM, inputs: dict):
    with TorchProfiler() as profiler:
        profiler.record_step("start_forward_pass")
        outputs = model(**inputs)
        profiler.record_step("end_forward_pass")
        loss = outputs.loss

        profiler.record_step("start_backward_pass")
        loss.backward()
        profiler.record_step("end_backward_pass")

    df = profiler.get_flops_by_step()
    forward_flops = int(df.loc["start_forward_pass", "flops"])
    backward_flops = int(df.loc["start_backward_pass", "flops"])

    return forward_flops, backward_flops


def measure_generation_flops_of_batch(model: AutoModelForCausalLM, inputs: dict, output_sequence_length: int):
    with TorchProfiler() as profiler:
        profiler.record_step("start_generation")
        _ = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=output_sequence_length,
            eos_token_id=None,
            forced_eos_token_id=None,
            early_stopping=False
        )
        profiler.record_step("end_generation")

    df = profiler.get_flops_by_step()
    generation_flops = int(df.loc["start_generation", "flops"])

    return generation_flops


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Create a table with training FLOPs for different sequence lengths and batch sizes.")
    parser.add_argument("--create-train-table", action="store_true")
    parser.add_argument("--create-generation-table", action="store_true")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-new-tokens", type=int)

    args = parser.parse_args()
    if args.create_generation_table:
        sequence_lengths = [i for i in range(1, 3107, 16)] + [3107]
        create_generation_flops_table([args.batch_size], sequence_lengths, [args.num_new_tokens])
    if args.create_train_table:
        create_train_flops_table(args.batch_size, range(1, 3107))
    fix_permissions(get_adapter_pool_path())
