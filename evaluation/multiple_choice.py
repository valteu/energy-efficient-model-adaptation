import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from tp_helper.flops import get_forward_flops, ModelType
from benchmark.profiler import NvidiaProfiler


def _process_batch(
    stems: list,
    options_list: list,
    target_options: list,
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    model_type: ModelType
):
    amount_correct_answers_in_batch = 0

    prompts = [_apply_mc_question_template(stem, tokenizer) for stem in stems]
    option_ids = [tokenizer.convert_tokens_to_ids(o) for o in options_list]

    outputs, flops = _batched_single_token_inference(model, tokenizer, prompts, option_ids, model_type)

    for output, target_option in zip(outputs, target_options):
        predicted_token = tokenizer.decode(output, skip_special_tokens=True).strip()
        is_correct = predicted_token.lower() == target_option.lower()
        if is_correct:
            amount_correct_answers_in_batch += 1

    return amount_correct_answers_in_batch, flops


def evaluate_by_multiple_choice(
    model,
    tokenizer,
    dataset: Dataset,
    batch_size: int = 16,
    profiler: NvidiaProfiler = None,
    model_type: ModelType = None
):
    model.eval()
    dataset_size = len(dataset["stem"])

    dataset = dataset.add_column("target_option", [
        dataset["options"][i][dataset["correct_option_indices"][i][0]]
        for i in range(dataset_size)
    ])

    total_amount_correct_answers = 0
    flop_list = []

    for batch_start_index in range(0, dataset_size, batch_size):
        batch_end_index = min(batch_start_index + batch_size, dataset_size)

        stems = dataset["stem"][batch_start_index:batch_end_index]
        options_list = dataset["options"][batch_start_index:batch_end_index]
        target_options = dataset["target_option"][batch_start_index:batch_end_index]

        if profiler:
            profiler.record_step("evaluate_a_mc_batch_start")

        correct_in_batch, flops = _process_batch(
            stems=stems,
            options_list=options_list,
            target_options=target_options,
            tokenizer=tokenizer,
            model=model,
            model_type=model_type
        )
        if profiler:
            profiler.record_step("evaluate_a_mc_batch_end")

        total_amount_correct_answers += correct_in_batch
        flop_list.append(flops)

    accuracy = total_amount_correct_answers / dataset_size if dataset_size > 0 else 0.0

    results = {
        "accuracy": accuracy,
        "total_correct": total_amount_correct_answers,
        "total_questions": dataset_size,
    }

    return results, flop_list


def _apply_mc_question_template(stem: str, tokenizer: AutoTokenizer):
    chat = [{"role": "user", "content": stem}]
    text = tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    return text


def _batched_single_token_inference(
    model: PeftModel,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    option_ids: list,
    model_type: ModelType
):
    device = model.device
    tokenizer.padding_side = "left"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tokenized_inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**tokenized_inputs)
        batch_size, sequence_length = tokenized_inputs.input_ids.shape
        forward_flops = get_forward_flops(batch_size, sequence_length, model_type)
        flops_info = {
            "type": "multiple_choice_inference",
            "in_batch_dim": [batch_size, sequence_length],
            "batch_size": batch_size,
            "flops": forward_flops
        }

        logits = outputs.logits
        last_token_logits = logits[:, -1, :]

        max_options = max(len(o) for o in option_ids)
        padded_option_ids = [
            opt_list + [tokenizer.pad_token_id] * (max_options - len(opt_list))
            for opt_list in option_ids
        ]

        try:
            option_ids_tensor = torch.tensor(padded_option_ids, device=device, dtype=torch.long)
        except Exception as e:
            print(f"Error creating option_ids_tensor: {e}")
            return [tokenizer.pad_token_id] * batch_size, {"flops": 0}
        option_logits = last_token_logits.gather(1, option_ids_tensor)
        padding_mask = (option_ids_tensor == tokenizer.pad_token_id)
        option_logits.masked_fill_(padding_mask, -float('inf'))

        predicted_option_indices = torch.argmax(option_logits, dim=-1)
        chosen_option_ids = option_ids_tensor[torch.arange(len(option_ids_tensor)), predicted_option_indices]

    return chosen_option_ids.cpu().tolist(), flops_info


if __name__ == "__main__":
    import json
    import multiprocessing as mp
    from pathlib import Path
    from transformers import AutoModelForCausalLM

    RESULT_PATH = Path(__file__).parent.parent / "experiments" / "iid_results_test_del.jsonl"
    DATASET_ON_DISK = "/sc/projects/sci-herbrich/chair/lora-bp/valentin.teutschbein/datasets/mc_dflt_mmlu_all"
    ADAPTERS = [
        # "base_model",
        # "nlg_e2e_nlg_ff_v1",
        # "nlg_e2e_nlg_lora_v1",
        # "nlg_gigaword_summarization_lora_v1",
        # "nlg_rocstories_title_answer_generation_lora_v1",
        # "nlg_samsum_ff_v1",
        # "nlg_samsum_lora_v1",
        # "nlg_scruples_anecdotes_title_generation_lora_v1",
        # "nlg_web_nlg_ff_v1",
        # "nlg_web_nlg_lora_v1",
        # "nlu_boolq_ff_v1",
        # "nlu_boolq_lora_v1",
        "nlu_civil_comments_insult_lora_v1",
        # "nlu_civil_comments_obscenity_lora_v1",
        # "nlu_civil_comments_severtoxicity_lora_v1",
        # "nlu_civil_comments_sexuallyexplicit_lora_v1",
        # "nlu_civil_comments_threat_lora_v1",
        # "nlu_civil_comments_toxicity_lora_v1",
        # "nlu_commonsense_qa_ff_v1",
        # "nlu_commonsense_qa_lora_v1",
        # "nlu_imdb_lora_v1",
        # "nlu_mnli_ff_v1",
        # "nlu_mnli_lora_v1",
        # "nlu_sentiment140_lora_v1",
        # "nlu_winogrande_ff_v1",
        # "nlu_winogrande_lora_v1",
        # "nlu_yelp_polarity_lora_v1",
        # "qa_cosmoqa_answer_generation_lora_v1",
        # "qa_dflt_mmlu_all_ff_v1",
        # "qa_dflt_mmlu_all_lora_v1",
        # "qa_dflt_mmlu_humanities_ff_v1",
        # "qa_dflt_mmlu_humanities_lora_v1",
        # "qa_dflt_mmlu_other_ff_v1",
        # "qa_dflt_mmlu_other_lora_v1",
        # "qa_dflt_mmlu_social_sciences_ff_v1",
        # "qa_dflt_mmlu_social_sciences_lora_v1",
        # "qa_dflt_mmlu_stem_ff_v1",
        # "qa_dflt_mmlu_stem_lora_v1",
        # "qa_logi_qa_ff_v1",
        # "qa_logi_qa_lora_v1",
        # "qa_math_qa_ff_v1",
        # "qa_math_qa_lora_v1",
        # "qa_mctaco_answer_generation_transient_stationary_lora_v1",
        # "qa_mmlu_all_ff_v1",
        # "qa_mmlu_all_lora_v1",
        # "qa_mmlu_humanities_ff_v1",
        # "qa_mmlu_humanities_lora_v1",
        # "qa_mmlu_other_ff_v1",
        # "qa_mmlu_other_lora_v1",
        # "qa_mmlu_social_sciences_ff_v1",
        # "qa_mmlu_social_sciences_lora_v1",
        # "qa_mmlu_stem_ff_v1",
        # "qa_mmlu_stem_lora_v1",
        # "qa_quoref_answer_generation_lora_v1"
    ]
    ADAPTERS.reverse()

    # --- helper: read adapters already evaluated in the JSONL
    def read_already_done(path: Path):
        done = set()
        if not path.exists():
            return done
        with path.open("r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if "adapter" in obj:
                        done.add(obj["adapter"])
                except json.JSONDecodeError:
                    # ignore bad lines
                    continue
        return done

    # --- worker: evaluate a single adapter (returns dict)
    def evaluate_adapter(adapter: str):
        """
        This runs in a worker process. It should return a dict that's JSON-serializable:
        {
          "adapter": "<name>",
          ...score fields...,
          "error": "<error msg>" (optional, present on failure)
        }
        """
        try:
            # local imports inside worker (safer for multiprocessing)
            from tp_helper import ModelConfig
            from transformers import AutoModelForCausalLM
            from datasets import load_from_disk

            # load dataset inside worker (safe for pickling issues)
            dataset = load_from_disk(DATASET_ON_DISK)["mc_test"]

            model_config = ModelConfig()
            adapter_path = "/sc/projects/sci-herbrich/chair/lora-bp/valentin.teutschbein/adapters/" + adapter if adapter else ""
            # apply adapter / ff checkpoint as in your original logic
            if "_" in adapter:
                parts = adapter.split("_")
                # defensive: ensure there's at least two parts
                if len(parts) >= 2:
                    pre_type = parts[-2]
                    if pre_type == "lora":
                        # load and set adapter on the provided model
                        model_config.model.load_adapter(adapter_path, adapter_name="test")
                        model_config.model.set_adapter("test")
                    elif pre_type == "ff":
                        # load a full finetuned checkpoint
                        model_config.model = AutoModelForCausalLM.from_pretrained(adapter_path, device_map="auto")

            model, tokenizer = model_config.get_model(), model_config.get_tokenizer()

            # evaluate (evaluate_by_multiple_choice must be defined/imported at module level)
            score, details = evaluate_by_multiple_choice(model, tokenizer, dataset)

            result = {"adapter": adapter, **score}
            # optionally include details if you want -- comment/uncomment as needed
            # result["details"] = details
            del model_config.model, model_config.tokenizer
            return result

        except Exception as e:
            # return an error record so the main process can log it
            return {"adapter": adapter, "error": str(e)}

    # --- main orchestration ---
    existing = read_already_done(RESULT_PATH)
    pending = [a for a in ADAPTERS if a not in existing]

    if not pending:
        print("All adapters already evaluated; nothing to do.")
    else:
        print(f"{len(pending)} adapters to evaluate (skipping {len(existing)} already-present adapters).")

        # Use a pool of 4 workers. We'll write results as they come back to avoid concurrent file writes.
        pool = mp.Pool(processes=1)

        try:
            # imap_unordered yields results as they finish
            for res in pool.imap_unordered(evaluate_adapter, pending):
                # pretty print to console
                adapter_name = res.get("adapter", "<unknown>")
                if "error" in res:
                    print(f"[ERROR] {adapter_name}: {res['error']}")
                else:
                    print(adapter_name)
                    # print compact score fields
                    score_fields = {k: v for k, v in res.items() if k != "adapter"}
                    print(score_fields)
                print("-" * 50)

                # append to JSONL once each result arrives
                RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
                with open(RESULT_PATH, "a") as f:
                    f.write(json.dumps(res) + "\n")

        finally:
            pool.close()
            pool.join()
