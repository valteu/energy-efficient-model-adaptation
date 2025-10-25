import torch
import math
from torch.utils.data import DataLoader
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer, logging
from datasets import Dataset
from tp_helper.flops import ModelType, get_generation_flops, get_forward_flops
from benchmark.profiler import NvidiaProfiler


class DataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.padding_token = tokenizer.pad_token_id
        self.loss_mask_token = -100

    def _stack_and_pad(
        self,
        tensors,
        padding_side: str = "right",
        pad_token: int = None,
        pad_to_multiple_of: int = 16,
    ):
        if pad_token is None:
            pad_token = self.padding_token

        longest_sample_length = max(tensor.size(0) for tensor in tensors)

        if pad_to_multiple_of is not None:
            longest_sample_length = (longest_sample_length + pad_to_multiple_of - 1) // pad_to_multiple_of * pad_to_multiple_of

        padded_tensors = []
        for tensor in tensors:
            padding = (0, longest_sample_length - tensor.size(0)) if padding_side == "right" else (longest_sample_length - tensor.size(0), 0)
            padded_tensors.append(torch.nn.functional.pad(tensor, padding, value=pad_token))

        return torch.stack(padded_tensors, dim=0)

    def _feature_to_tensor(self, feature):
        return torch.tensor(feature) if not isinstance(feature, torch.Tensor) else feature

    def __call__(self, features, padding_side: str = "right"):

        input_ids = [self._feature_to_tensor(f["input_ids"]) for f in features]
        labels = [
            (self._feature_to_tensor(f["labels"]) if "labels" in f else self._feature_to_tensor(f["input_ids"]))
            for f in features
        ]
        attention_masks = [torch.ones_like(inp) for inp in input_ids]
        batch = {
            "input_ids": self._stack_and_pad(input_ids, padding_side=padding_side),
            "attention_mask": self._stack_and_pad(attention_masks, padding_side=padding_side, pad_token=0),
            "labels": self._stack_and_pad(labels, pad_token=self.loss_mask_token, padding_side=padding_side),
        }
        return batch


class ScoreDict:
    def __init__(self, precision: float, recall: float, fmeasure: float):
        self.precision = precision
        self.recall = recall
        self.fmeasure = fmeasure

    def __repr__(self):
        return f"ScoreDict(precision={self.precision}, recall={self.recall}, fmeasure={self.fmeasure})"


def evaluate_by_perplexity(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    dataset: Dataset,
    batch_size: int = 16,
    model_type: ModelType = None,
    profiler: NvidiaProfiler = None
):
    device = next(model.parameters()).device

    model.eval()
    total_loss = 0.0
    total_tokens = 0

    samples = []
    for el in dataset:
        question_tokens = tokenizer(el['question'])
        answer_tokens = tokenizer(el['answer'])
        samples.append({
            "input_ids": question_tokens["input_ids"] + answer_tokens["input_ids"],
            "attention_mask": question_tokens["attention_mask"] + answer_tokens["attention_mask"],
            "labels": [-100] * len(question_tokens["input_ids"]) + answer_tokens["input_ids"]
        })
    data_collator = DataCollator(tokenizer)

    dataloader = DataLoader(
        Dataset.from_list(samples),
        batch_size=batch_size,
        collate_fn=data_collator,
        shuffle=False
    )
    flops = []

    with torch.no_grad():
        for batch in dataloader:
            if profiler:
                profiler.record_step("evaluate_perplexity_batch_start")
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss

            if profiler:
                profiler.record_step("evaluate_perplexity_batch_end")

            forward_flops = get_forward_flops(batch_size, batch["input_ids"].shape[1], model_type)
            flops.append({
                "type": "perplexity",
                "in_batch_dim": list(batch["input_ids"].shape),
                "batch_size": batch_size,
                "flops": forward_flops
            })

            valid_tokens = (batch['labels'] != -100).sum().item()

            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    perplexity = math.exp(avg_loss)

    model.train()
    return perplexity, flops


def evaluate_by_rouge(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    dataset: Dataset,
    batch_size: int = 16,
    model_type: ModelType = None,
    profiler: NvidiaProfiler = None
):
    model.eval()
    rouge_scores = []
    dataset_size = len(dataset["question"])
    rouge_scorer_instance = rouge_scorer.RougeScorer(['rougeL', 'rouge1', 'rouge2'], use_stemmer=True)
    logging.set_verbosity_error()
    flops = []

    for start_index in range(0, dataset_size, batch_size):
        end_index = min(start_index + batch_size, dataset_size)
        prompt_batch = dataset["question"][start_index:end_index]
        target_answer_list = dataset["answer"][start_index:end_index]

        if profiler:
            profiler.record_step("evaluate_rouge_batch_start")
        generated_answers, flop = _batched_inference(model, tokenizer, prompt_batch, model_type)

        if profiler:
            profiler.record_step("evaluate_rouge_batch_end")

        flops.append(flop)

        for generated_answer, target_answer in zip(generated_answers, target_answer_list):

            if not generated_answer or not target_answer:
                scores = {
                    'rougeL': ScoreDict(0.0, 0.0, 0.0),
                    'rouge1': ScoreDict(0.0, 0.0, 0.0),
                    'rouge2': ScoreDict(0.0, 0.0, 0.0)
                }

            else:
                scores = rouge_scorer_instance.score(target_answer, generated_answer)
            rouge_scores.append(scores)

    if not rouge_scores:
        return {
            'rougeL': {'precision': 0.0, 'recall': 0.0, 'fmeasure': 0.0},
            'rouge1': {'precision': 0.0, 'recall': 0.0, 'fmeasure': 0.0},
            'rouge2': {'precision': 0.0, 'recall': 0.0, 'fmeasure': 0.0}
        }, flops
    return {
        rouge_type: {
            measure: sum(getattr(score_dict[rouge_type], measure) for score_dict in rouge_scores) / len(rouge_scores)
            for measure in ['precision', 'recall', 'fmeasure']
        }
        for rouge_type in rouge_scores[0]
    }, flops


def _apply_chat_template(question: str, tokenizer: AutoTokenizer):
    chat = [{"role": "user", "content": question}]
    text = tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    return text


def _batched_inference(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, prompt_batch: list, model_type: ModelType = None):
    prompts = [
        _apply_chat_template(question=question, tokenizer=tokenizer)
        for question in prompt_batch
    ]
    device = model.device
    tokenizer.padding_side = "left"
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
    result_ids = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=256,
        pad_token_id=tokenizer.pad_token_id,
        do_sample=False,
    )
    input_dim = inputs.input_ids.shape[1]
    masked_result = result_ids[:, input_dim:]
    decoded_result = tokenizer.batch_decode(masked_result, skip_special_tokens=True)

    flops = None
    if model_type:
        flops = {
            "type": "generation",
            "in_batch_dim": list(inputs.input_ids.shape),
            "generated_batch_dim": list(result_ids.shape),
            "flops": get_generation_flops(inputs.input_ids, masked_result, model_type)
        }
    return decoded_result, flops


if __name__ == "__main__":
    from tp_helper import ModelConfig
    from datasets import load_from_disk
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_config = ModelConfig()
    # adapter = "/sc/projects/sci-herbrich/chair/lora-bp/valentin.teutschbein/merged_adapters/e2e_nlg_tiesbo/ties_0_9"
    # adapter = "/sc/projects/sci-herbrich/chair/lora-bp/valentin.teutschbein/merged_adapters/e2e_nlg_tiesbo/ties_0_9/"
    # adapter = "/sc/projects/sci-herbrich/chair/lora-bp/valentin.teutschbein/merged_adapters/lora_soups_nlg_e2e_nlg_2e-05_vera_nlg_e2e_nlg"
    # adapter = "/sc/projects/sci-herbrich/chair/lora-bp/valentin.teutschbein/adapters/old_mmlu_all_lora"
    # adapter = "/sc/projects/sci-herbrich/chair/lora-bp/valentin.teutschbein/adapters/nlg_e2e_nlg_ff_rerun_v1"
    # ds = "qa_logiqa_new"
    ds = "nlg_web_nlg"
    dataset_path = f"/sc/projects/sci-herbrich/chair/lora-bp/valentin.teutschbein/datasets/{ds}"
    dataset = load_from_disk(dataset_path)["qa_validation"]
    model, tokenizer = model_config.get_model(), model_config.get_tokenizer()
    # score, _ = evaluate_by_rouge(model, tokenizer, dataset)
    # print(f"Dataset: {ds}")
    # print("Without adapter:")
    # print(score)
    # adapter = f"/sc/projects/sci-herbrich/chair/lora-bp/valentin.teutschbein/adapters/{ds}_lora_v1/"
    adapter = f"/sc/projects/sci-herbrich/chair/lora-bp/valentin.teutschbein/adapters/nlg_web_nlg_lora_v1/"
    model_config.model.load_adapter(adapter, adapter_name="test")
    model_config.model.set_adapter("test")
    model_config.model = AutoModelForCausalLM.from_pretrained(adapter, device_map="auto")
    model, tokenizer = model_config.get_model(), model_config.get_tokenizer()
    score, _ = evaluate_by_rouge(model, tokenizer, dataset)
    print("With adapter:")
    print(score)
