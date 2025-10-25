import json

import torch
from dotenv import load_dotenv
from transformers import AutoTokenizer, PreTrainedTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from trl import DataCollatorForCompletionOnlyLM

from tp_helper.paths import get_adapters_path

load_dotenv()


class ModelConfig:
    model_id = "meta-llama/Llama-3.2-1B-Instruct"
    padding_token = "<|finetune_right_pad_id|>"

    def __init__(self, lora_config: LoraConfig = None):
        self.lora_config = lora_config
        self.load_model()
        self._apply_lora_adapter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, truncation=False)
        self.tokenizer.add_special_tokens({"pad_token": self.padding_token})
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

    def get_model(self):
        return self.model

    def get_base_model(self):
        self.model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=self.model_id,
            device_map="auto",
            torch_dtype=torch.bfloat16
        )
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        return self.model

    def get_tokenizer(self):
        return self.tokenizer

    def load_model(self):
        self.model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=self.model_id,
            device_map="auto",
            torch_dtype=torch.bfloat16
        )

    def reset_to_base_model(self):
        del self.model
        self.load_model()
        self._apply_lora_adapter()

    def _apply_lora_adapter(self):
        if self.lora_config is not None:
            self.model = get_peft_model(self.model, self.lora_config)

    def load_merged_adapter(self, adapter_path: str, adapter_name: str):
        print(f"Loading merged adapter from: {adapter_path}")
        if not (adapter_path / "adapter_model.safetensors").exists():
            raise FileNotFoundError(f"Adapter not found at {adapter_path}")
        self.model.load_adapter(
            adapter_path,
            adapter_name=adapter_name
        )
        self.model.set_adapter(adapter_name)
        print(f"Successfully loaded adapter '{adapter_name}'.")

    def get_best_adapter_step(self, adapter_path: str):
        logs = {}
        if (adapter_path / "experiment_config.json").exists():
            with open(adapter_path / "experiment_config.json", "r") as f:
                logs = json.load(f).get("logs", {})
        elif (adapter_path / "events.json").exists():
            with open(adapter_path / "events.json", "r") as f:
                logs = json.load(f)
        log_types = list(set([log.get("type", "info") for log in logs]))
        eval_type = "mc" if "mc" in log_types else "rouge" if "rouge" in log_types else "perplexity"

        def extract_score_from_log(log: dict):
            eval_content = log.get("content", {})
            if eval_type == "mc":
                return eval_content.get("accuracy", 0)
            elif eval_type == "rouge":
                return eval_content.get("rougeL", {}).get("fmeasure", 0)
            elif eval_type == "perplexity":
                return eval_content.get("perplexity", 0)
            else:
                raise ValueError(f"Unknown evaluation type: {eval_type}")

        best_step = None
        best_score = 0
        for log in logs:
            if log.get("type", "info") == eval_type:
                if best_step is None or extract_score_from_log(log) > best_score:
                    best_step = log["step"]
                    best_score = extract_score_from_log(log)
        return best_step

    def load_best_adapter_checkpoint(self, adapter_name: str, source: str = "pool", custom_path: str = None, name: str = None):
        if source == "pool":
            adapter_path = get_adapters_path() / adapter_name
        elif source == "custom":
            if custom_path is None:
                raise ValueError("Custom path must be provided when source is 'custom'")
            adapter_path = custom_path / adapter_name
        self.model.load_adapter(
            adapter_path,
            adapter_name=adapter_name.replace(".", "_") if name is None else name
        )


def setup_collator(tokenizer: PreTrainedTokenizer):
    training_marker = calculate_encoded_assistant_header_tokens(tokenizer)

    return DataCollatorForCompletionOnlyLM(
        response_template=training_marker,
        tokenizer=tokenizer,
    )


def calculate_encoded_assistant_header_tokens(tokenizer: PreTrainedTokenizer):
    training_marker_text = "<|start_header_id|>assistant<|end_header_id|>"
    return tokenizer.encode(training_marker_text, add_special_tokens=False)[1:]
