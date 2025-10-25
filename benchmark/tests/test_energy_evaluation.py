"""test for the energy evaluator"""

# pylint: disable=redefined-outer-name
from typing import Any

import plotly
import pytest
import torch
from datasets import Dataset, Split
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark.evaluation.energy_evaluation import (
    EnergyEvaluationArguments,
    ModelEnergyEvaluator,
    extrapolate_training_flops,
)


@pytest.fixture(scope="module")
def llama():
    """Returns the llama-3 model and tokenizer"""
    model_name = "meta-llama/Llama-3.2-1B"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires cuda",
    allow_module_level=True,
)
def test_training_flops_extrapolation(llama):
    """Test the training flops extrapolation of the energy evaluator"""
    model, tokenizer = llama
    total_flops = extrapolate_training_flops(
        model,
        tokenizer,
        num_training_samples=100_000,
        num_tokens_per_sequence=512,
        batch_size=16,
        num_epochs=3,
        num_gradient_accumulation_steps=2,
    )
    assert isinstance(total_flops, int)
    assert total_flops > 0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires cuda",
    allow_module_level=True,
)
class TestEnergyEvaluationWithGemma:
    """test the energy evaluation with the gemma-2 model"""

    @pytest.fixture(scope="class")
    def gemma2(self) -> tuple[torch.nn.Module, Any]:
        """Returns the gemma-2 model and tokenizer"""
        model_name = "google/gemma-2-2b-it"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
        ).to(
            device,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        return model, tokenizer

    @pytest.fixture(scope="class")
    def evaluator(self, gemma2, eval_arguments) -> ModelEnergyEvaluator:
        """Returns the energy evaluator initialized with the gemma-2 model"""
        return ModelEnergyEvaluator(*gemma2, args=eval_arguments, verbose=True)

    @pytest.fixture(scope="class")
    def eval_arguments(self) -> EnergyEvaluationArguments:
        """Returns the energy evaluation arguments"""
        return EnergyEvaluationArguments(
            num_samples=10,
            input_length=100,
            num_warmup_samples=3,
            nvidia_query_interval=10,
        )

    def test_init_with_dataset(self, gemma2):
        """Test the initialization of the energy evaluator with a dataset"""

        def dataset_generator():
            for i in range(10):
                yield dict(
                    input_ids=torch.tensor([i]),
                    labels=torch.tensor([i]),
                    attention_mask=torch.tensor([1]),
                )

        dataset = Dataset.from_generator(dataset_generator, split=Split.TEST)
        ModelEnergyEvaluator(*gemma2, dataset=dataset)

    def test_generate_random_dataset(self, evaluator):
        """Test the random dataset generator of the evaluator"""
        # pylint: disable=protected-access
        num_samples = 10
        input_length = 100
        dataset = evaluator._generate_random_dataset()  # noqa: SLF001
        assert dataset.shape == (num_samples, 3)
        assert len(dataset[0]["input_ids"]) == input_length

    def test_evaluation(self, evaluator):
        """Test the evaluation of the model"""
        metrics = evaluator.evaluate()
        assert isinstance(metrics, dict)
        assert "forward_energy_mean" in metrics
        assert "forward_energy_sem" in metrics
        assert "forward_flops_sum" in metrics
        assert "backward_energy_mean" in metrics
        assert "backward_energy_sem" in metrics
        assert "backward_flops_sum" in metrics
        assert "forward_gpu_time_mean" in metrics
        assert "forward_gpu_time_sem" in metrics
        assert "forward_cpu_time_mean" in metrics
        assert "forward_cpu_time_sem" in metrics
        assert metrics["forward_flops_sum"] == 522_954_451_221
        assert metrics["backward_flops_sum"] == 1_046_476_693_000
        print("Evaluation of Gemma-2 model:")
        print(
            f"Forward Energy: {metrics['forward_energy_mean']:.2f} Ws (sem: {metrics['forward_energy_sem']:.2f} Ws)",
        )
        print(
            f"Forward CPU Time: {metrics['forward_cpu_time_mean']:.2f} us (sem: {metrics['forward_cpu_time_sem']:.2f} us)",
        )
        print(
            f"Forward GPU Time: {metrics['forward_gpu_time_mean']:.2f} us (sem: {metrics['forward_gpu_time_sem']:.2f} us)",
        )
        print(f"Forward FLOPs: {metrics['forward_flops_sum']:_}")
        print(
            f"Backward Energy: {metrics['backward_energy_mean']:.2f} Ws (sem: {metrics['backward_energy_sem']:.2f} Ws)",
        )
        print(
            f"Backward CPU Time: {metrics['backward_cpu_time_mean']:.2f} us (sem: {metrics['backward_cpu_time_sem']:.2f} us)",
        )
        print(
            f"Backward GPU Time: {metrics['backward_gpu_time_mean']:.2f} us (sem: {metrics['backward_gpu_time_sem']:.2f} us)",
        )
        print(f"Backward FLOPs: {metrics['backward_flops_sum']:_}")

    def test_nvidia_plot(self, evaluator):
        """Test the nvidia energy plots"""
        fig = evaluator.nvidia_plot("forward")
        assert isinstance(fig, plotly.graph_objects.Figure)
