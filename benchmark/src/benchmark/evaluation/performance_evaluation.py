"""Performance evaluation module (using lm_eval_harness)."""

import os

from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
import datasets
from benchmark.evaluation.evaluation import ModelEvaluator

datasets.config.HF_DATASETS_TRUST_REMOTE_CODE = True

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_DATASETS_TRUST_REMOTE_CODE"] = "true"


class ModelPerformanceEvaluator(ModelEvaluator):
    """Evaluates a model's performance on tasks supported by lm_eval_harness (e.g. GLUE)
    and returns a dictionary of metrics.
    """

    def __init__(
        self,
        model,
        tokenizer,
        few_shot: int = 0,
        verbose: bool = False,
    ):
        """Args:
        model (torch.nn.Module): The model to evaluate (HuggingFace compatible).
        tokenizer (transformers.PreTrainedTokenizer): The tokenizer for the model.
        few_shot (int, optional): Number of few-shot examples to use in prompting.
        verbose (bool, optional): Verbosity of the evaluation.

        """
        super().__init__(model, tokenizer, verbose)
        self.eval_model = HFLM(pretrained=model, tokenizer=tokenizer)
        self.few_shot = few_shot
        self.task_manager = TaskManager()
        self.task_groups = {
            key: el["yaml_path"].split("tasks/")[-1].split("/")[0]
            for key, el in self.task_manager.task_index.items()
            if isinstance(el["yaml_path"], str)
        }

    def evaluate(self, execute: list[str] = None) -> dict[str, float | str]:
        """Runs the lm_eval_harness to compute performance metrics on the specified tasks.
        Returns a dictionary containing metrics per task.

        Args:
            execute (List[str], optional): List of GLUE tasks or any tasks recognized
                by lm_eval_harness. Must be the harness IDs, for example
                ["sst2", "mrpc", ...].
                If None, defaults to a subset of GLUE tasks.

        """
        if execute is None:
            execute = [
                "sst2",
                "mrpc",
                "qqp",
                "mnli",
                "mnli_mismatch",
                "qnli",
                "rte",
                "wnli",
            ]
        assert all(task in self.task_manager.all_tasks for task in execute), (
            "Unknown tasks given in the execute list"
        )

        eval_config = {
            "model": self.eval_model,
            "tasks": execute,
            "num_fewshot": self.few_shot,
            "batch_size": "auto",
            "device": str(self.device),
        }

        eval_results = evaluator.simple_evaluate(**eval_config)

        results = {}
        for task in execute:
            if task in self.task_groups:
                key = f"{self.task_groups[task]}_{task}"
                task_results = eval_results["results"][task]
                for task_key, task_value in task_results.items():
                    if task_key == "alias":
                        continue
                    if "_stderr" in task_key:
                        results[f"{key}_{task_key.split('_')[0]}_sem"] = float(task_value)
                    elif ",none" in task_key:
                        results[f"{key}_{task_key.split(',')[0]}_score"] = float(task_value)
                    else:
                        results[f"{key}_{task_key}"] = float(task_value)
                print(f"Task {task} not found in results.")
            else:
                for task_key, task_value in eval_results["results"].items():
                    if "alias" in task_value and task.split("_")[-1] in task_value["alias"]:
                        for metric_key, metric_value in task_value.items():
                            if metric_key == "alias":
                                continue
                            if "_stderr" in metric_key:
                                results[f"{task}_{metric_key.split('_')[0]}_sem"] = float(metric_value)
                            elif ",none" in metric_key:
                                results[f"{task}_{metric_key.split(',')[0]}_score"] = float(metric_value)
                            else:
                                results[f"{task}_{metric_key}"] = float(metric_value)
        if not results:
            import ipdb; ipdb.set_trace()

        if self.verbose:
            print("==== LMEval Harness Results ====")
            for k, v in results.items():
                print(k, ":", v)

        print(results)
        return results
