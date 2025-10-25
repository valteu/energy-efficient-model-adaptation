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
import pandas as pd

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

    data = []

    for rep in range(10):
        print(rep)
        for interval in tqdm([10] + list(range(50, 2000, 50))):
            with NvidiaProfiler(interval=interval, cache_file=NVIDIA_CHACHE_FILE, force_cache=True) as prof:

                for i, batch in tqdm(
                    enumerate(data_loader),
                    total=len(data_loader),
                    desc="Processing batches",
                ):
                    optimizer.zero_grad()
                    batch = {k: v.to("cuda") for k, v in batch.items()}

                    prof.record_step(f"forward")
                    outputs = model(**batch)

                    # torch.cuda.synchronize()

                    prof.record_step(f"backward")
                    outputs.loss.backward()

                    # torch.cuda.synchronize()

                    prof.record_step(f"optimizer")
                    optimizer.step()

                    # torch.cuda.synchronize()

                prof.record_step("__other__")
                torch.cuda.synchronize()

            for step in ["forward", "backward", "optimizer"]:
                # print(f"Interval: {interval} ms, Step: {step}")
                energy = prof.get_total_energy(record_steps=[step])
                # print(f"Energy consumed: {energy} J")
                time_taken = prof.get_total_time(record_steps=[step])
                # print(f"Time taken: {time_taken} s")
                data.append(
                    {
                        "interval": interval,
                        "step": step,
                        "energy": energy,
                        "time": time_taken,
                        "rep": rep,
                    }
                )

            df = pd.DataFrame(data)
            print(df)
            df.to_csv("out/impact_of_query_interval.csv", index=False)
