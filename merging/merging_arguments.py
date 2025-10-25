from dataclasses import dataclass
from pathlib import Path
from enum import StrEnum


@dataclass
class MergeMethod(StrEnum):
    CAT = "cat"
    LINEAR = "linear"
    SVD = "svd"
    TIES = "ties"
    TIES_SVD = "ties_svd"
    DARE_LINEAR = "dare_linear"
    DARE_TIES = "dare_ties"
    DARE_LINEAR_SVD = "dare_linear_svd"
    DARE_TIES_SVD = "dare_ties_svd"
    MAGNITUDE_PRUNE = "magnitude_prune"
    MAGNITUDE_PRUNE_SVD = "magnitude_prune_svd"


@dataclass
class MergingArguments:
    output_folder: Path
    source_adapter_names: list[str]
    weights: list[float] = None
    weight_grid_bounds: tuple[float, float] = (0.0, 1.0)
    weight_grid_step: float = 0.1
    dataset: list[str] = None
    optimization_dataset: str = None
    optimization_validation: str = None  # "rouge" | "mc" | "perplexity"
    hyperparameter_search: str = None  # "grid" | "bo" | None

    def to_dict(self):
        return {
            "source_adapter_names": self.source_adapter_names,
            "result_adapter_name": self.result_adapter_name,
            "weights": self.weights,
            "hyperparameter_search": self.hyperparameter_search,
            "optimization_dataset": self.optimization_dataset,
        }


@dataclass
class MergingConfig:
    merging_method: list[MergeMethod]
    density: list[float]
    merging_args: MergingArguments
