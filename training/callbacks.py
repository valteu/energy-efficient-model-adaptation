from abc import abstractmethod
from typing import TYPE_CHECKING

import torch
if TYPE_CHECKING:
    from training import Trainer
from evaluation import evaluate_by_multiple_choice, evaluate_by_rouge, evaluate_by_perplexity


class TrainerCallback:

    def set_trainer(self, trainer: "Trainer"):
        self.trainer = trainer
        self.args = trainer.args
        self.state = trainer.state
        self.validation_dataset = trainer.validation_dataset
        self.tokenizer = trainer.tokenizer
        self.model = trainer.model

    @abstractmethod
    def on_step_begin(self):
        pass

    @abstractmethod
    def on_step_end(self):
        pass

    @abstractmethod
    def on_epoch_begin(self):
        pass

    @abstractmethod
    def on_epoch_end(self):
        pass

    @abstractmethod
    def on_training_begin(self):
        pass

    @abstractmethod
    def on_training_end(self):
        pass

    @abstractmethod
    def on_evaluate(self):
        pass


class MCCallback(TrainerCallback):

    def evaluate(self):
        pad_side = self.tokenizer.padding_side
        metrics = evaluate_by_multiple_choice(
            model=self.model,
            tokenizer=self.tokenizer,
            dataset=self.validation_dataset,
            batch_size=self.args.per_device_eval_batch_size,
        )
        self.state.add_event_log("mc", metrics)
        self.tokenizer.padding_side = pad_side

    def on_evaluate(self):
        self.evaluate()

    def on_training_begin(self):
        self.evaluate()

    def on_training_end(self):
        self.evaluate()


class RougeCallback(TrainerCallback):

    def on_evaluate(self):
        pad_side = self.tokenizer.padding_side
        metrics, flops = evaluate_by_rouge(
            model=self.model,
            tokenizer=self.tokenizer,
            dataset=self.validation_dataset,
            batch_size=self.args.per_device_eval_batch_size,
            model_type=self.trainer.model_type,
        )
        self.state.add_event_log("flops", content=flops)
        self.state.add_event_log("rouge", metrics)
        self.tokenizer.padding_side = pad_side

    def on_training_begin(self):
        pad_side = self.tokenizer.padding_side
        metrics, flops = evaluate_by_rouge(
            model=self.model,
            tokenizer=self.tokenizer,
            dataset=self.validation_dataset,
            batch_size=self.args.per_device_eval_batch_size,
            model_type=self.trainer.model_type,
        )
        self.state.add_event_log("flops", content=flops)
        self.state.add_event_log("rouge", metrics)
        self.tokenizer.padding_side = pad_side

    def on_training_end(self):
        pad_side = self.tokenizer.padding_side
        metrics, flops = evaluate_by_rouge(
            model=self.model,
            tokenizer=self.tokenizer,
            dataset=self.validation_dataset,
            batch_size=self.args.per_device_eval_batch_size,
            model_type=self.trainer.model_type,
        )
        self.state.add_event_log("flops", content=flops)
        self.state.add_event_log("rouge", metrics)
        self.tokenizer.padding_side = pad_side


class PerplexityCallback(TrainerCallback):
    total_flops = 0
    best_pplx = float("inf")
    best_step = None

    def evaluate(self):
        pad_side = self.tokenizer.padding_side
        metrics, flops = evaluate_by_perplexity(
            model=self.model,
            tokenizer=self.tokenizer,
            dataset=self.validation_dataset,
            batch_size=self.args.per_device_eval_batch_size,
            model_type=self.trainer.model_type,
            profiler=self.trainer.profiler
        )
        self.state.add_event_log("flops", content=flops)
        self.total_flops += sum([v["flops"] for v in flops])
        self.state.add_event_log("pplx", metrics)
        if metrics < self.best_pplx:
            self.best_pplx = metrics
            self.best_step = self.state.step
        self.tokenizer.padding_side = pad_side

    def on_evaluate(self):
        self.evaluate()

    def on_training_begin(self):
        self.evaluate()

    def on_training_end(self):
        self.evaluate()
        self.trainer.total_eval_flops += self.total_flops
        self.trainer.best_evals["pplx"] = {"score": self.best_pplx, "step": self.best_step}
        self.state.add_event_log("best_pplx", self.best_pplx)
        self.state.add_event_log("best_step", self.best_step)
        self.state.add_event_log("total_pplx_flops", self.total_flops)


class ModelCheckpointCallback(TrainerCallback):

    def checkpoint(self):
        if self.state.step % self.args.save_steps == 0:
            is_soups = bool(len([(n, p) for n, p in self.model.named_parameters() if 'soups_alphas' in n]))
            if is_soups:
                full_state = self.model.state_dict()
                filtered_state = {
                    name: param
                    for name, param in full_state.items()
                    if "soups_alphas" in name
                }

                ckpt_dir = self.trainer.output_directory_path / f"checkpoint-{self.state.step}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save(filtered_state, ckpt_dir / "pytorch_model.bin")
            else:
                self.model.save_pretrained(self.trainer.output_directory_path / f"checkpoint-{self.state.step}")
            self.state.add_event_log("info", f"Checkpoint saved at step {self.state.step}")

    def on_step_end(self):
        self.checkpoint()

    def on_training_end(self):
        self.checkpoint()
