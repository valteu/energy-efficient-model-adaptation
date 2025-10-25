import os
from pathlib import Path
import math
import numpy as np
from tqdm import tqdm
import re

import torch
from torch.utils.data import DataLoader
from datasets import Dataset
from transformers import TrainingArguments, AutoModelForCausalLM, AutoTokenizer
from benchmark.profiler import NvidiaProfiler

from training import State, DataCollator, ModelCheckpointCallback
from tp_helper.flops import ModelType, get_train_flops

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class Trainer:

    def __init__(
        self,
        args: TrainingArguments,
        model: AutoModelForCausalLM,
        train_dataset: Dataset,
        validation_dataset: Dataset,
        tokenizer: AutoTokenizer,
        collator: DataCollator,
        callbacks: list,
        verbose: bool = True,
        cache_dir: str | None = None,
        model_type: ModelType = ModelType.LORA,
        profiler: NvidiaProfiler = None,
        load_best_model_at_end: bool = True,
        resume_from_checkpoint: str | Path = None,
        treat_eval_steps_as_percentage: bool = False,
    ):
        self.args = args
        self.model = model
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.tokenizer = tokenizer
        self.collator = collator
        self.callbacks = callbacks
        self.verbose = verbose
        self.output_directory_path = Path(args.output_dir)
        self.model_type = model_type
        self.profiler = profiler
        self.load_best_model_at_end = load_best_model_at_end
        self.resume_from_checkpoint = Path(resume_from_checkpoint) if resume_from_checkpoint else None

        # Initialize state with resume information
        self.state = State(
            amount_steps=args.num_train_epochs * math.ceil(len(train_dataset) / (args.per_device_train_batch_size * max(1, args.gradient_accumulation_steps))),
            verbose=self.verbose,
            logging_steps=args.logging_steps,
            cache_dir=cache_dir,
            resume_mode=bool(resume_from_checkpoint)
        )
        if treat_eval_steps_as_percentage:
            args.eval_steps = max(1, int((args.eval_steps / 100) * (self.state.amount_steps / args.num_train_epochs)))
            if self.verbose:
                print(f"Interpreting eval_steps as percentage, setting eval_steps to {args.eval_steps}")

        self.save_steps = args.eval_steps if args.eval_steps else None
        if self.save_steps:
            self.callbacks.append(ModelCheckpointCallback())
        self.total_eval_flops = 0
        self.total_train_flops = 0
        self.best_evals = {}

        # Handle checkpoint resuming
        self.starting_step = 0
        self.starting_epoch = 0
        if self.resume_from_checkpoint:
            self._load_checkpoint()

    def _load_checkpoint(self):
        """Load model and training state from checkpoint."""
        if not self.resume_from_checkpoint.exists():
            print(f"Warning: Checkpoint path {self.resume_from_checkpoint} does not exist. Starting fresh.")
            return

        # Extract step number from checkpoint directory name
        checkpoint_step = self._extract_step_from_checkpoint_path(self.resume_from_checkpoint)

        if checkpoint_step is None:
            print(f"Warning: Could not extract step from checkpoint path {self.resume_from_checkpoint}")
            return

        print(f"Loading checkpoint from step {checkpoint_step}")

        try:
            if (self.resume_from_checkpoint / "adapter_config.json").exists():
                self.model.load_adapter(self.resume_from_checkpoint, adapter_name="resume_checkpoint", device_map="auto")
                self.model.set_adapter("resume_checkpoint")
                if self.verbose:
                    print(f"Loaded LoRA adapter from {self.resume_from_checkpoint}")
            else:
                self.model = AutoModelForCausalLM.from_pretrained(self.resume_from_checkpoint, device_map="auto")
                if self.verbose:
                    print(f"Loaded full model from {self.resume_from_checkpoint}")
        except Exception as e:
            print(f"Error loading model checkpoint: {e}")
            return

        # Load and truncate logs
        self.state.load_existing_logs(checkpoint_step)

        # Set starting position
        self.starting_step = checkpoint_step
        self.starting_epoch = self._calculate_epoch_from_step(checkpoint_step)

        # Update state
        self.state.step = checkpoint_step
        self.state.epoch = self.starting_epoch

        print(f"Resuming training from step {self.starting_step}, epoch {self.starting_epoch}")

    def _extract_step_from_checkpoint_path(self, checkpoint_path: Path) -> int:
        """Extract step number from checkpoint directory name."""
        match = re.search(r'checkpoint-(\d+)', checkpoint_path.name)
        return int(match.group(1)) if match else None

    def _calculate_epoch_from_step(self, step: int) -> int:
        """Calculate epoch number from step number."""
        steps_per_epoch = math.ceil(len(self.train_dataset) / self.args.per_device_train_batch_size)
        return step // steps_per_epoch

    def _calculate_batches_to_skip(self, target_step: int) -> int:
        """Calculate number of batches to skip to resume from target step."""
        return target_step

    def _skip_batches(self, data_loader, num_to_skip: int):
        """Create an iterator that skips the specified number of batches."""
        iterator = iter(data_loader)
        skipped = 0

        while skipped < num_to_skip:
            try:
                next(iterator)
                skipped += 1
                if skipped % 100 == 0:  # Progress indicator
                    print(f"Skipped {skipped}/{num_to_skip} batches...")
            except StopIteration:
                # If we've exhausted the dataset, start over
                iterator = iter(data_loader)

        print(f"Finished skipping {skipped} batches. Resuming training...")
        return iterator

    def train(self, resume_from_checkpoint: str | Path = None):
        # Override checkpoint if passed to train method
        if resume_from_checkpoint:
            self.resume_from_checkpoint = Path(resume_from_checkpoint)
            self._load_checkpoint()

        for callback in self.callbacks:
            callback.set_trainer(self)

        self.tokenizer.padding_side = "right"
        self.model.train()

        self.output_directory_path.mkdir(parents=False, exist_ok=True)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.args.learning_rate, weight_decay=0.01)

        # Load optimizer state if checkpoint exists
        if self.resume_from_checkpoint:
            optimizer_path = self.resume_from_checkpoint / "optimizer.pt"
            if optimizer_path.exists():
                try:
                    optimizer.load_state_dict(torch.load(optimizer_path))
                    if self.verbose:
                        print("Loaded optimizer state from checkpoint")
                except Exception as e:
                    print(f"Warning: Could not load optimizer state: {e}")

        self._call_callback("on_training_begin")

        # Calculate which epoch to start from
        start_epoch = self.starting_epoch

        for epoch in range(start_epoch, self.args.num_train_epochs):
            # Update state epoch (continuing from where we left off or starting fresh)
            if epoch == start_epoch and self.resume_from_checkpoint:
                # Don't increment if we're resuming from the same epoch
                pass
            else:
                self.state.epoch += 1

            self._call_callback("on_epoch_begin")

            data_batches = DataLoader(
                dataset=self.train_dataset,
                collate_fn=self.collator,
                batch_size=self.args.per_device_train_batch_size,
                worker_init_fn=lambda id: np.random.seed(id + epoch)
            )

            # Skip batches if resuming
            if epoch == start_epoch and self.resume_from_checkpoint:
                batches_to_skip = self._calculate_batches_to_skip(self.starting_step)
                if batches_to_skip > 0:
                    print(f"Skipping {batches_to_skip} batches to resume from step {self.starting_step}")
                    batch_iterator = self._skip_batches(data_batches, batches_to_skip)
                    remaining_batches = len(data_batches) - batches_to_skip
                    batch_iterator = tqdm(
                        batch_iterator,
                        desc=f"Epoch {self.state.epoch}/{self.args.num_train_epochs} (Resumed)",
                        total=remaining_batches,
                        dynamic_ncols=True,
                        leave=False
                    )
                else:
                    batch_iterator = tqdm(
                        data_batches,
                        desc=f"Epoch {self.state.epoch}/{self.args.num_train_epochs}",
                        dynamic_ncols=True,
                        leave=False
                    )
            else:
                batch_iterator = tqdm(
                    data_batches,
                    desc=f"Epoch {self.state.epoch}/{self.args.num_train_epochs}",
                    dynamic_ncols=True,
                    leave=False
                )

            for batch in batch_iterator:
                self._call_callback("on_step_begin")
                if self.profiler:
                    self.profiler.record_step("train_step_start")

                batch = {k: v.to("cuda") for k, v in batch.items()}
                outputs = self.model(**batch)
                loss = outputs.loss / self.args.gradient_accumulation_steps
                loss.backward()

                if self.model_type:
                    flops = get_train_flops(batch["input_ids"], self.model_type)
                    self.total_train_flops += flops
                    self.state.add_event_log(type="flops", content={"type": "train", "batch_dim": list(batch['input_ids'].shape), "flops": flops})

                # Only increment step if we're not resuming or we're past the resume point
                if not self.resume_from_checkpoint or self.state.step >= self.starting_step:
                    self.state.step += 1

                if self.state.step % self.args.gradient_accumulation_steps == 0:
                    optimizer.step()
                    self.model.zero_grad()

                self.state.add_event_log("loss", loss.item())
                batch_iterator.set_postfix(step=self.state.step, loss=f"{loss.item():.4f}")
                if self.profiler:
                    self.profiler.record_step("train_step_end")
                self._call_callback("on_step_end")
                if self.state.step % self.args.eval_steps == 0:
                    self._call_callback("on_evaluate")

            self._call_callback("on_epoch_end")

            if self.state.step % self.args.gradient_accumulation_steps != 0:
                optimizer.step()
                self.model.zero_grad()

        self._call_callback("on_training_end")

        if self.load_best_model_at_end:
            best_checkpoint_path = None
            for callback in self.callbacks:
                if hasattr(callback, "best_step"):
                    best_checkpoint_path = self.output_directory_path / f"checkpoint-{callback.best_step}"
            if best_checkpoint_path and best_checkpoint_path.exists():
                if self.verbose:
                    print(f"Loading best model from {best_checkpoint_path})")
                if best_checkpoint_path / "adapter_config.json" in best_checkpoint_path.iterdir():
                    self.model.load_adapter(best_checkpoint_path, adapter_name="best_checkpoint", device_map="auto")
                    self.model.set_adapter("best_checkpoint")
                elif best_checkpoint_path / "pytorch_model.bin" in best_checkpoint_path.iterdir():
                    self.model.load_state_dict(torch.load(best_checkpoint_path / "pytorch_model.bin"), strict=False)
                else:
                    self.model = AutoModelForCausalLM.from_pretrained(best_checkpoint_path, device_map="auto")
        self.state.add_event_log("total_train_flops", self.total_train_flops)

    def _call_callback(self, method_name: str):
        for callback in self.callbacks:
            getattr(callback, method_name, lambda x: x)()
