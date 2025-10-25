from statistics import mean, stdev
import time
import os
import torch
import random
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling
from datasets import Dataset, Split
from tqdm import tqdm
from torch.utils.data import DataLoader

from src.benchmark.profiler import NvidiaProfiler


def generate_random_dataset(num_samples, input_length, batch_size, tokenizer, verbose=False) -> Dataset:
    input_ids = []
    tokenizer_vocab = list(tokenizer.vocab.keys())[:3]
    for _ in tqdm(
        range(num_samples * batch_size),
        desc="Generating random dataset",
        disable=not verbose,
    ):
        random_tokens = [random.choice(tokenizer_vocab) for _ in range(input_length)]
        input_ids_sample = tokenizer.convert_tokens_to_ids(random_tokens)
        input_ids_sample = torch.Tensor(input_ids_sample).to(torch.int64)
        input_ids.append(input_ids_sample)

    attention_mask = torch.ones_like(input_ids[0]).to(torch.int64)
    dataset = Dataset.from_dict(
        {
            "input_ids": input_ids,
            "labels": input_ids,
            "attention_mask": [attention_mask] * num_samples * batch_size,
        },
        split=Split.TEST,
    )
    return dataset


if __name__ == "__main__":
    load_dotenv()
    NUM_SAMPLES = 10
    BATCH_SIZE = 16
    SEQUENCE_LENGTH = 128

    NVIDIA_CHACHE_FILE = "out/nvidia_tmp.csv"
    NVIDIA_INTERVAL = 60

    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")
    dataset = generate_random_dataset(NUM_SAMPLES, SEQUENCE_LENGTH, BATCH_SIZE, tokenizer, verbose=True)
    collate_fn = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    data_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        collate_fn=collate_fn,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

    model.to("cuda")
    test_batch = next(iter(data_loader))
    test_batch = {k: v.to("cuda") for k, v in test_batch.items()}
    outputs = model(**test_batch)
    outputs.loss.backward()
    optimizer.step()

    with NvidiaProfiler(interval=NVIDIA_INTERVAL, cache_file=NVIDIA_CHACHE_FILE, force_cache=True) as prof:

        for i, batch in tqdm(
            enumerate(data_loader),
            total=len(data_loader),
            desc="Processing batches",
        ):
            optimizer.zero_grad()
            batch = {k: v.to("cuda") for k, v in batch.items()}

            prof.record_step(f"forward_sync")
            outputs = model(**batch)

            torch.cuda.synchronize()

            prof.record_step(f"backward_sync")
            outputs.loss.backward()

            torch.cuda.synchronize()

            prof.record_step(f"optimizer_sync")
            optimizer.step()

            torch.cuda.synchronize()

        prof.record_step("__other__")
        torch.cuda.synchronize()
        time.sleep(3)

        for i, batch in tqdm(
            enumerate(data_loader),
            total=len(data_loader),
            desc="Processing batches",
        ):
            optimizer.zero_grad()
            batch = {k: v.to("cuda") for k, v in batch.items()}

            prof.record_step(f"forward_async")
            outputs = model(**batch)

            prof.record_step(f"backward_async")
            outputs.loss.backward()

            prof.record_step(f"optimizer_async")
            optimizer.step()

    # print(prof.get_total_energy(), "Total energy consumed")
    # print(prof.get_total_time(), "Total time taken")
    # print(prof.get_total_energy(record_steps=["forward"]), "Energy consumed during forward pass")
    # print(prof.get_total_energy(record_steps=["backward"]), "Energy consumed during backward pass")
    # print(prof.get_total_energy(record_steps=["optimizer"]), "Energy consumed during optimizer step")
    # print(prof.get_total_energy(record_steps=["Load model"]), "Energy consumed during Load model step")
    # print(prof.get_total_time(record_steps=["forward"]), "time consumed during forward pass")
    # print(prof.get_total_time(record_steps=["backward"]), "time consumed during backward pass")
    # print(prof.get_total_time(record_steps=["optimizer"]), "time consumed during optimizer step")
    # print(prof.get_total_time(record_steps=["Load model"]), "time consumed during Load model step")

    for prc in ["forward", "backward", "optimizer"]:
        for apr in ["sync", "async"]:
            energy_measurements = prof.get_total_energy(record_steps=[f"{prc}_{apr}"], return_data=True)
            avg = mean(energy_measurements)
            sem = stdev(energy_measurements) / (len(energy_measurements) ** 0.5)
            print(f"Average energy consumed during {prc} {apr}: {avg:.2f} J (SEM: {sem:.2f})")

            time_measurements = prof.get_total_time(record_steps=[f"{prc}_{apr}"], return_data=True)
            avg = mean(time_measurements)
            sem = stdev(time_measurements) / (len(time_measurements) ** 0.5)
            print(f"Average time taken during {prc} {apr}: {avg:.2f} s (SEM: {sem:.2f})")

    fig = prof.get_time_series_plot()
    fig.show()
