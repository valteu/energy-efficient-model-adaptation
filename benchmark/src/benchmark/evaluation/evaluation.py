"""Module for the evaluation of a model."""

from abc import abstractmethod

import torch


class ModelEvaluator:
    """Abstract class for the evaluation of a model."""

    def __init__(self, model, tokenizer, verbose) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.verbose = verbose

    @abstractmethod
    def evaluate(self, execute: list[str | None] | None = None) -> dict[str, float]:
        """Abstract evaluate method
        Args:
            execute (List[str], optional): list of execution types to evaluate.
            Defaults to None.

        Returns:
            Dict[str, Union[float, str]]: dictionary with the metrics

        """  # noqa: D205
        return {}
