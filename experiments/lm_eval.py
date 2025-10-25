import argparse
import json
import os
import time
from pathlib import Path
import fcntl

import torch

from transformers import AutoModelForCausalLM, AutoTokenizer
from benchmark.evaluation.performance_evaluation import ModelPerformanceEvaluator
from tp_helper import ModelConfig, get_adapters_path

# Datasets (same as your original)
DATASETS = [
    "commonsense_qa",
    "mnli",
    "boolq",
    "winogrande",
    "mathqa",
    "logiqa",
    "cola",
    "mrpc",
    "qnli",
    "rte",
    "sst2"
]

# ADAPTERS list: keep in sync with the sbatch file below
ADAPTERS = [
    None,
    "nlg_e2e_nlg_ff_v1",
    "nlg_e2e_nlg_lora_v1",
    "nlg_gigaword_summarization_lora_v1",
    "nlg_rocstories_title_answer_generation_lora_v1",
    "nlg_samsum_ff_v1",
    "nlg_samsum_lora_v1",
    "nlg_scruples_anecdotes_title_generation_lora_v1",
    "nlg_web_nlg_ff_v1",
    "nlg_web_nlg_lora_v1",
    "nlu_boolq_ff_v1",
    "nlu_boolq_lora_v1",
    "nlu_civil_comments_insult_lora_v1",
    "nlu_civil_comments_obscenity_lora_v1",
    "nlu_civil_comments_severtoxicity_lora_v1",
    "nlu_civil_comments_sexuallyexplicit_lora_v1",
    "nlu_civil_comments_threat_lora_v1",
    "nlu_civil_comments_toxicity_lora_v1",
    "nlu_cola_ff_v1",
    "nlu_cola_lora_v1",
    "nlu_glue_ff_v1",
    "nlu_glue_lora_v1",
    "nlu_imdb_lora_v1",
    "nlu_mnli_ff_v1",
    "nlu_mnli_lora_v1",
    "nlu_mrpc_ff_v1",
    "nlu_mrpc_lora_v1",
    "nlu_qnli_ff_v1",
    "nlu_qnli_lora_v1",
    "nlu_rte_ff_v1",
    "nlu_rte_lora_v1",
    "nlu_sentiment140_lora_v1",
    "nlu_sst2_ff_v1",
    "nlu_sst2_lora_v1",
    "nlu_winogrande_ff_v1",
    "nlu_winogrande_lora_v1",
    "nlu_yelp_polarity_lora_v1",
    "qa_commonsense_qa_ff_v1",
    "qa_commonsense_qa_lora_v1",
    "qa_cosmoqa_answer_generation_lora_v1",
    "qa_dflt_mmlu_all_ff_v1",
    "qa_dflt_mmlu_all_lora_v1",
    "qa_dflt_mmlu_humanities_ff_v1",
    "qa_dflt_mmlu_humanities_lora_v1",
    "qa_dflt_mmlu_other_ff_v1",
    "qa_dflt_mmlu_other_lora_v1",
    "qa_dflt_mmlu_social_sciences_ff_v1",
    "qa_dflt_mmlu_social_sciences_lora_v1",
    "qa_dflt_mmlu_stem_ff_v1",
    "qa_dflt_mmlu_stem_lora_v1",
    "qa_logi_qa_ff_v1",
    "qa_logi_qa_lora_v1",
    "qa_math_qa_ff_v1",
    "qa_math_qa_lora_v1",
    "qa_mctaco_answer_generation_transient_stationary_lora_v1",
    "qa_mmlu_all_ff_v1",
    "qa_mmlu_all_lora_v1",
    "qa_mmlu_humanities_ff_v1",
    "qa_mmlu_humanities_lora_v1",
    "qa_mmlu_other_ff_v1",
    "qa_mmlu_other_lora_v1",
    "qa_mmlu_social_sciences_ff_v1",
    "qa_mmlu_social_sciences_lora_v1",
    "qa_mmlu_stem_ff_v1",
    "qa_mmlu_stem_lora_v1",
    "qa_piqa_ff_v1",
    "qa_piqa_lora_v1",
    "qa_quoref_answer_generation_lora_v1"
]

# Shared output file (same file for all tasks)
DEFAULT_JSONL = Path(__file__).parent / "lm_eval_results_with_glue.jsonl"


def evaluate_model(model_name: str, tasks: list[str]):
    model, tokenizer = None, None

    if not model_name or model_name in ("base_model", "None"):
        model_config = ModelConfig()
        model, tokenizer = model_config.get_model(), model_config.get_tokenizer()
    elif "lora" in model_name:
        adapter_path = get_adapters_path() / model_name
        model_config = ModelConfig()
        # load adapter onto model (implementation-dependent)
        model_config.model.load_adapter(adapter_path, adapter_name=model_name)
        model, tokenizer = model_config.get_model(), model_config.get_tokenizer()
    elif model_name.split("_")[-2] == "ff":
        model_path = get_adapters_path() / model_name
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
        )
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct", truncation=False)
        if not tokenizer.pad_token:
            tokenizer.add_special_tokens({"pad_token": "<|finetune_right_pad_id|>"})
            model.config.pad_token_id = tokenizer.pad_token_id
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    # try to move model to cuda if available
    if torch.cuda.is_available() and getattr(model, "to", None):
        try:
            model.to("cuda")
        except Exception:
            pass

    evaluator = ModelPerformanceEvaluator(model=model, tokenizer=tokenizer, few_shot=0, verbose=False)
    print(f"Evaluating {model_name} on tasks: {tasks}")
    return evaluator.evaluate(execute=tasks)


def load_existing_models_with_lock(jsonl_path: Path, lock_file):
    """Return set of models already present in jsonl. Assumes lock_file already locked."""
    models = set()
    if not jsonl_path.exists():
        return models
    # Move pointer to start
    lock_file.seek(0)
    for line in lock_file:
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            if "model" in r:
                models.add(r["model"])
        except Exception:
            # ignore broken lines
            continue
    return models


def append_result_with_lock(jsonl_path: Path, result_obj: dict):
    """
    Open the jsonl and use fcntl.flock to get an exclusive lock while we:
      - read existing models (to avoid duplicates)
      - append if not present
    """
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    # open file for read/update so we can read existing contents while holding lock
    with open(jsonl_path, "a+", encoding="utf-8") as fh:
        # acquire exclusive lock
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0)
            existing = load_existing_models_with_lock(jsonl_path, fh)
            model_name = result_obj.get("model")
            if model_name in existing:
                print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Model '{model_name}' already present in {jsonl_path}, skipping append.")
                return False
            # append and flush+fsync
            fh.seek(0, os.SEEK_END)
            fh.write(json.dumps(result_obj, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Appended result for '{model_name}' to {jsonl_path}")
            return True
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=None, help="Index into ADAPTERS list (preferred)")
    parser.add_argument("--adapter", type=str, default=None, help="Adapter name (overrides index if provided)")
    parser.add_argument("--jsonl", type=str, default=str(DEFAULT_JSONL), help="Shared jsonl path")
    args = parser.parse_args()

    # Determine adapter
    adapter = None
    if args.index is not None:
        if args.index < 0 or args.index >= len(ADAPTERS):
            raise SystemExit(f"index out of range (0..{len(ADAPTERS) - 1})")
        adapter = ADAPTERS[args.index]
    elif args.adapter is not None:
        adapter = None if args.adapter in ("", "base_model", "None") else args.adapter
    else:
        raise SystemExit("Require --index or --adapter")

    model_name = adapter if adapter else "base_model"

    try:
        res = evaluate_model(adapter, DATASETS)
    except Exception as e:
        print(f"Evaluation for '{model_name}' failed: {e}")
        res = {"error": str(e)}

    result_obj = {
        "model": model_name,
        "results": res,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    }

    # Append to common jsonl with locking
    jsonl_path = Path(args.jsonl)
    appended = append_result_with_lock(jsonl_path, result_obj)
    if not appended:
        print("No append (already present).")
    else:
        print("Append successful.")


if __name__ == "__main__":
    main()
