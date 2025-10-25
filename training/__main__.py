import argparse
import re
from argparse import Namespace as parserArguments
from pathlib import Path

from transformers import TrainingArguments
from peft import LoraConfig

from benchmark.profiler import NvidiaProfiler

from . import DataCollator, Trainer, PerplexityCallback
from tp_helper import get_adapters_path, ModelConfig, prepare_datasets, get_dataset, save_experiment_config
from tp_helper.flops import ModelType
from evaluation import evaluate_by_multiple_choice, evaluate_by_rouge


def parse_args():
    parser = argparse.ArgumentParser(description="Training CLI")

    parser.add_argument("--batch-size", type=int, help="Batch size for training", default=16)
    parser.add_argument("--dataset", type=str, required=True, help="DatasetID indicating where the dataset is located inside of the shared cluster storage")
    parser.add_argument("--train-split", type=str, default="qa_train", help="Train split name (e.g. 'qa_train')")
    parser.add_argument("--validation-method", type=str, default="rouge", choices=["mc", "rouge"], help="Validation method: 'mc' for multiple choice, 'rouge' for text generation")
    parser.add_argument("--rank", type=int, help="Rank parameter (optional)", default=16)
    parser.add_argument("--lora-alpha", type=int, help="LoRA alpha value (optional)", default=32)
    parser.add_argument("--fine-tuning-method", type=str, required=True, choices=["lora", "ff"], help="Fine-tuning method")
    parser.add_argument("--epochs", type=int, help="Number of training epochs (optional)", default=10)
    parser.add_argument("--learning-rate", type=float, help="Learning rate (optional)", default=5e-5)
    parser.add_argument("--lora-dropout", type=float, help="LoRA dropout", default=0.05)
    parser.add_argument("--logging-steps", type=int, help="Logging steps", default=20)
    parser.add_argument("--evaluation-steps", type=int, help="Evaluation steps", default=25)
    parser.add_argument("--gradient-accumulation-steps", type=int, help="Gradient accumulation steps", default=1)
    parser.add_argument("--verbose", dest="verbose", action="store_true", help="Enable verbose output")
    parser.add_argument("--silent", dest="verbose", action="store_false", help="Disable verbose output")
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoint if available", default=False)
    parser.add_argument("--rerun", action="store_true", help="Do not resume from existing checkpoint even if available", default=False)

    parser.set_defaults(verbose=True)

    args = parser.parse_args()

    return args


def get_lora_config(args: parserArguments):
    return LoraConfig(
        r=args.rank,
        lora_alpha=args.lora_alpha,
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
        lora_dropout=args.lora_dropout,
    )


def get_adapter_path(dataset_name: str, fine_tuning_method: str, resume: bool = True, rerun: bool = False) -> Path:
    """
    Get adapter path. If resume=True and path exists, return existing path.
    Otherwise, create new versioned path.
    """
    base_path = get_adapters_path()
    base_name = f"{dataset_name}_{fine_tuning_method}"
    if rerun:
        base_name += "_rerun_2"  # Fixed: was basename instead of base_name

    if resume and not rerun:  # Don't resume if rerun is True
        # Check if base adapter exists
        existing_path = base_path / base_name
        if existing_path.exists() and existing_path.is_dir():
            return existing_path

        # Check for latest versioned adapter
        pattern = re.compile(rf"^{re.escape(base_name)}_v(\d+)$")
        versions = []
        for path in base_path.iterdir():
            if path.is_dir():
                match = pattern.match(path.name)
                if match:
                    versions.append((int(match.group(1)), path))

        if versions:
            # Return the latest version
            latest_version_path = max(versions, key=lambda x: x[0])[1]
            return latest_version_path

    # Create new versioned path
    pattern = re.compile(rf"^{re.escape(base_name)}_v(\d+)$")
    versions = []
    for path in base_path.iterdir():
        if path.is_dir():
            match = pattern.match(path.name)
            if match:
                versions.append(int(match.group(1)))

    next_version = max(versions, default=0) + 1
    return base_path / f"{base_name}_v{next_version}"


def find_latest_checkpoint(output_dir: Path) -> tuple[Path, int]:
    """
    Find the latest checkpoint directory and return it with the step number.
    Returns (None, 0) if no checkpoints found.
    """
    if not output_dir.exists():
        return None, 0

    checkpoint_pattern = re.compile(r"^checkpoint-(\d+)$")
    checkpoints = []

    for path in output_dir.iterdir():
        if path.is_dir():
            match = checkpoint_pattern.match(path.name)
            if match:
                step = int(match.group(1))
                checkpoints.append((step, path))

    if not checkpoints:
        return None, 0

    latest_step, latest_path = max(checkpoints, key=lambda x: x[0])
    return latest_path, latest_step


def load_and_truncate_logs(log_file: Path, checkpoint_step: int) -> list:
    """
    Load logs from file and truncate after the last checkpoint step.
    Returns the truncated logs list.
    """
    if not log_file.exists():
        return []

    logs = []
    checkpoint_log_idx = -1

    with open(log_file, 'r') as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            try:
                log_entry = eval(line)  # Note: Consider using json.loads if logs are JSON formatted
                logs.append(log_entry)

                # Check if this is a checkpoint save log for our target step
                if (log_entry.get('type') == 'info' and
                    isinstance(log_entry.get('content'), str) and
                    f'Checkpoint saved at step {checkpoint_step}' in log_entry.get('content', '') and
                        log_entry.get('step') == checkpoint_step):
                    checkpoint_log_idx = len(logs) - 1

            except (SyntaxError, ValueError) as e:
                print(f"Warning: Could not parse log line {line_idx}: {line}")
                continue

    # Truncate logs after the checkpoint
    if checkpoint_log_idx >= 0:
        logs = logs[:checkpoint_log_idx + 1]
        print(f"Truncated logs after checkpoint step {checkpoint_step}. Kept {len(logs)} log entries.")

    return logs


def create_resumable_data_iterator(dataset, start_step: int, batch_size: int, gradient_accumulation_steps: int = 1):
    """
    Create a data iterator that skips to the correct position for resuming training.
    """
    # Calculate how many samples to skip
    # Each step processes batch_size * gradient_accumulation_steps samples
    samples_per_step = batch_size * gradient_accumulation_steps
    samples_to_skip = start_step * samples_per_step

    print(f"Resuming from step {start_step}. Skipping {samples_to_skip} samples.")

    # Create iterator and skip the required number of samples
    dataset_iter = iter(dataset)
    for _ in range(samples_to_skip):
        try:
            next(dataset_iter)
        except StopIteration:
            # If we've exhausted the dataset, we need to cycle through it
            dataset_iter = iter(dataset)
            next(dataset_iter)

    return dataset_iter


def parse_input_args_to_training_args(args: parserArguments):
    output_path = get_adapter_path(args.dataset, args.fine_tuning_method, args.resume, args.rerun)
    output_path.mkdir(parents=True, exist_ok=True)

    return TrainingArguments(
        output_dir=output_path,
        save_strategy="epoch",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.evaluation_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps
    )


def main(training_args: TrainingArguments, lora_config: LoraConfig = None, verbose: bool = True, resume: bool = True, rerun: bool = False):
    model_type = ModelType.LORA if lora_config else ModelType.FFT
    model_config = ModelConfig(lora_config)

    # Check for existing checkpoint
    checkpoint_path = None
    resume_step = 0
    existing_logs = []

    if resume and not rerun:  # Don't resume if rerun is True
        checkpoint_path, resume_step = find_latest_checkpoint(Path(training_args.output_dir))
        if checkpoint_path:
            print(f"Found checkpoint at step {resume_step}: {checkpoint_path}")

            # Load logs and truncate after checkpoint
            log_file = Path(training_args.output_dir) / "logs.jsonl"
            existing_logs = load_and_truncate_logs(log_file, resume_step)
        else:
            print("No existing checkpoint found. Starting fresh training.")

    model = model_config.get_model()
    tokenizer = model_config.get_tokenizer()
    collator = DataCollator(tokenizer)

    prepared_train_dataset, validation_dataset = prepare_datasets(
        args.dataset,
        "qa_validation",
        tokenizer
    )

    callbacks = [PerplexityCallback()]

    trainer = Trainer(
        args=training_args,
        model=model,
        train_dataset=prepared_train_dataset,
        validation_dataset=validation_dataset,
        tokenizer=tokenizer,
        collator=collator,
        callbacks=callbacks,
        verbose=verbose,
        model_type=model_type,
        cache_dir=Path(training_args.output_dir),
        load_best_model_at_end=True,
        resume_from_checkpoint=checkpoint_path,  # This tells the trainer to resume
        treat_eval_steps_as_percentage=True
    )

    # Restore logs to trainer state if resuming
    if existing_logs:
        trainer.state.logs = existing_logs
        trainer.state.step = resume_step
        # Calculate epoch from step if needed
        if hasattr(trainer.state, 'epoch'):
            # Estimate epoch based on dataset size and steps
            total_steps_per_epoch = len(prepared_train_dataset) // (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps)
            trainer.state.epoch = resume_step // total_steps_per_epoch
        print(f"Restored {len(existing_logs)} log entries. Resuming from step {resume_step}")

    total_energy = None
    profiler_cache_path = Path(training_args.output_dir) / "profiler_cache.csv"
    if profiler_cache_path.exists():
        cache_files = list(Path(training_args.output_dir).glob("profiler_cache*.csv"))
        profiler_cache_path = profiler_cache_path.with_name(f"profiler_cache_v{len(cache_files)}.csv")

    with NvidiaProfiler(
        interval=100,
        cache_file=profiler_cache_path,
        force_cache=True,
    ) as profiler:
        trainer.profiler = profiler
        profiler.record_step("finetuning_start")
        trainer.train(resume_from_checkpoint=checkpoint_path)  # Pass checkpoint to train method
        profiler.record_step("finetuning_end")

    tmp_prof = NvidiaProfiler.from_cache(cache_file=profiler_cache_path)
    total_energy = tmp_prof.get_total_energy(record_steps=["finetuning_start", "evaluate_perplexity_batch_start", "evaluate_perplexity_batch_end", "train_step_start", "train_step_end"])
    train_energy = tmp_prof.get_total_energy(record_steps=["finetuning_start", "train_step_start", "train_step_end"])
    eval_energy = tmp_prof.get_total_energy(record_steps=["evaluate_perplexity_batch_start", "evaluate_perplexity_batch_end"])
    flops = {
        "eval": trainer.total_eval_flops,
        "train": trainer.total_train_flops,
        "total": trainer.total_eval_flops + trainer.total_train_flops
    }
    energy = {
        "total": total_energy,
        "train": train_energy,
        "eval": eval_energy
    }

    score = None
    best_evals = trainer.best_evals
    model.save_pretrained(training_args.output_dir)
    if args.validation_method == "mc":
        validation_dataset = get_dataset(args.dataset)["mc_validation"]
        score, _ = evaluate_by_multiple_choice(model, tokenizer, validation_dataset, batch_size=16, model_type=model_type)
        best_evals["accuracy"] = score["accuracy"]
    elif args.validation_method == "rouge":
        score, _ = evaluate_by_rouge(model, tokenizer, validation_dataset, batch_size=16, model_type=model_type)
        best_evals["rougel"] = score["rougeL"]
    save_experiment_config(trainer.state.logs, training_args, lora_config, flops, energy, best_evals)


if __name__ == "__main__":
    args = parse_args()
    training_args = parse_input_args_to_training_args(args)
    if args.fine_tuning_method == "lora":
        lora_config = get_lora_config(args)
    else:
        lora_config = None

    main(
        training_args=training_args,
        lora_config=lora_config,
        verbose=args.verbose,
        resume=args.resume,
        rerun=args.rerun,
    )
