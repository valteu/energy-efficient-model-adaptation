from enum import StrEnum
from benchmark.evaluation.performance_evaluation import ModelPerformanceEvaluator
from evaluation.generation import evaluate_by_rouge
from tp_helper import get_dataset


class Scenario(StrEnum):
    NLU_0 = "nlu_0"
    NLU_1 = "nlu_1"
    NLU_2 = "nlu_2"
    NLU_3 = "nlu_3"
    NLU_4 = "nlu_4"
    NLG_0 = "nlg_0"
    NLG_1 = "nlg_1"
    NLG_2 = "nlg_2"
    NLG_3 = "nlg_3"
    QA_0 = "qa_0"
    QA_1 = "qa_1"
    QA_2 = "qa_2"
    QA_3 = "qa_3"
    QA_VERA = "qa_vera"
    ABLATION_A_2 = "ablation_a_2"
    ABLATION_A_3 = "ablation_a_3"
    ABLATION_A_4 = "ablation_a_4"
    ABLATION_A_5 = "ablation_a_5"
    ABLATION_A_6 = "ablation_a_6"
    ABLATION_B_2 = "ablation_b_2"
    ABLATION_B_3 = "ablation_b_3"
    ABLATION_B_4 = "ablation_b_4"
    ABLATION_B_5 = "ablation_b_5"
    ABLATION_B_6 = "ablation_b_6"
    ABLATION_C_2 = "ablation_c_2"
    ABLATION_C_3 = "ablation_c_3"
    ABLATION_C_4 = "ablation_c_4"
    ABLATION_C_5 = "ablation_c_5"
    ABLATION_C_6 = "ablation_c_6"
    ABLATION_D_2 = "ablation_d_2"
    ABLATION_D_3 = "ablation_d_3"
    ABLATION_D_4 = "ablation_d_4"
    ABLATION_D_5 = "ablation_d_5"
    ABLATION_D_6 = "ablation_d_6"
    ABLATION_E_2 = "ablation_e_2"
    ABLATION_E_3 = "ablation_e_3"
    ABLATION_E_4 = "ablation_e_4"
    ABLATION_E_5 = "ablation_e_5"
    ABLATION_E_6 = "ablation_e_6"
    ABLATION_F_2 = "ablation_f_2"
    ABLATION_F_3 = "ablation_f_3"
    ABLATION_F_4 = "ablation_f_4"
    ABLATION_F_5 = "ablation_f_5"
    ABLATION_F_6 = "ablation_f_6"


def get_adapters_datasets(scenario: str):
    match scenario:

        # NLG
        case "nlg_0":
            adapters = [
                "qa_cosmoqa_answer_generation_lora_v1",
                "qa_dflt_mmlu_humanities_lora_v1",
                "nlu_rte_lora_v1",
            ]
            dataset = "nlg"
        case "nlg_1":
            adapters = [
                "qa_cosmoqa_answer_generation_lora_v1",
                "qa_dflt_mmlu_humanities_lora_v1",
                "nlg_samsum_lora_v1",
            ]
            dataset = "nlg"
        case "nlg_2":
            adapters = [
                "qa_cosmoqa_answer_generation_lora_v1",
                "nlg_web_nlg_lora_v1",
                "nlg_samsum_lora_v1",
            ]
            dataset = "nlg"
        case "nlg_3":
            adapters = [
                "nlg_e2e_nlg_lora_v1",
                "nlg_web_nlg_lora_v1",
                "nlg_samsum_lora_v1",
            ]
            dataset = "nlg"

        # QA
        case "qa_0":
            adapters = [
                "nlu_rte_lora_v1",
                "nlu_mrpc_lora_v1",
                "nlu_civil_comments_insult_lora_v1"
            ]
            dataset = "qa"
        case "qa_1":
            adapters = [
                "nlu_rte_lora_v1",
                "nlu_mrpc_lora_v1",
                "qa_math_qa_lora_v1"
            ]
            dataset = "qa"
        case "qa_2":
            adapters = [
                "nlu_rte_lora_v1",
                "qa_commonsense_qa_lora_v1",
                "qa_math_qa_lora_v1"
            ]
            dataset = "qa"
        case "qa_3":
            adapters = [
                "qa_logi_qa_lora_v1",
                "qa_commonsense_qa_lora_v1",
                "qa_math_qa_lora_v1"
            ]
            dataset = "qa"

        # NLU
        case "nlu_0":
            adapters = [
                "qa_dflt_mmlu_stem_lora_v1",
                "qa_dflt_mmlu_social_sciences_lora_v1",
                "qa_dflt_mmlu_other_lora_v1"
            ]
            dataset = "nlu"
        case "nlu_1":
            adapters = [
                "qa_dflt_mmlu_stem_lora_v1",
                "qa_dflt_mmlu_social_sciences_lora_v1",
                "nlu_sst2_lora_v1"
            ]
            dataset = "nlu"
        case "nlu_2":
            adapters = [
                "qa_dflt_mmlu_stem_lora_v1",
                "nlu_rte_lora_v1",
                "nlu_sst2_lora_v1"
            ]
            dataset = "nlu"
        case "nlu_3":
            adapters = [
                "nlu_mrpc_lora_v1",
                "nlu_rte_lora_v1",
                "nlu_sst2_lora_v1",
            ]
            dataset = "nlu"
        case "qa_vera":
            adapters = [
                "nlu_rte_lora_v1"
            ]
            dataset = "qa"

        # === A: original chain (mnli -> rte -> qnli -> mrpc -> boolq -> sst2) ===
        case "ablation_a_2":
            adapters = [
                "nlu_mnli_lora_v1",
                "nlu_rte_lora_v1"
            ]
            dataset = "nlu_mnli_rte"
        case "ablation_a_3":
            adapters = [
                "nlu_mnli_lora_v1",
                "nlu_rte_lora_v1",
                "nlu_qnli_lora_v1"
            ]
            dataset = "nlu_mnli_rte_qnli"
        case "ablation_a_4":
            adapters = [
                "nlu_mnli_lora_v1",
                "nlu_rte_lora_v1",
                "nlu_qnli_lora_v1",
                "nlu_mrpc_lora_v1"
            ]
            dataset = "nlu_mnli_rte_qnli_mrpc"
        case "ablation_a_5":
            adapters = [
                "nlu_mnli_lora_v1",
                "nlu_rte_lora_v1",
                "nlu_qnli_lora_v1",
                "nlu_mrpc_lora_v1",
                "nlu_boolq_lora_v1"
            ]
            dataset = "nlu_mnli_rte_qnli_mrpc_boolq"
        case "ablation_a_6":
            adapters = [
                "nlu_mnli_lora_v1",
                "nlu_rte_lora_v1",
                "nlu_qnli_lora_v1",
                "nlu_mrpc_lora_v1",
                "nlu_boolq_lora_v1",
                "nlu_sst2_lora_v1"
            ]
            dataset = "nlu_mnli_rte_qnli_mrpc_boolq_sst2"

        # === B: rotated by 1 (rte -> qnli -> mrpc -> boolq -> sst2 -> mnli) ===
        case "ablation_b_2":
            adapters = [
                "nlu_rte_lora_v1",
                "nlu_qnli_lora_v1"
            ]
            dataset = "nlu_rte_qnli"
        case "ablation_b_3":
            adapters = [
                "nlu_rte_lora_v1",
                "nlu_qnli_lora_v1",
                "nlu_mrpc_lora_v1"
            ]
            dataset = "nlu_rte_qnli_mrpc"
        case "ablation_b_4":
            adapters = [
                "nlu_rte_lora_v1",
                "nlu_qnli_lora_v1",
                "nlu_mrpc_lora_v1",
                "nlu_boolq_lora_v1"
            ]
            dataset = "nlu_rte_qnli_mrpc_boolq"
        case "ablation_b_5":
            adapters = [
                "nlu_rte_lora_v1",
                "nlu_qnli_lora_v1",
                "nlu_mrpc_lora_v1",
                "nlu_boolq_lora_v1",
                "nlu_sst2_lora_v1"
            ]
            dataset = "nlu_rte_qnli_mrpc_boolq_sst2"

        # === C: rotated by 2 (qnli -> mrpc -> boolq -> sst2 -> mnli -> rte) ===
        case "ablation_c_2":
            adapters = [
                "nlu_qnli_lora_v1",
                "nlu_mrpc_lora_v1"
            ]
            dataset = "nlu_qnli_mrpc"
        case "ablation_c_3":
            adapters = [
                "nlu_qnli_lora_v1",
                "nlu_mrpc_lora_v1",
                "nlu_boolq_lora_v1"
            ]
            dataset = "nlu_qnli_mrpc_boolq"
        case "ablation_c_4":
            adapters = [
                "nlu_qnli_lora_v1",
                "nlu_mrpc_lora_v1",
                "nlu_boolq_lora_v1",
                "nlu_sst2_lora_v1"
            ]
            dataset = "nlu_qnli_mrpc_boolq_sst2"
        case "ablation_c_5":
            adapters = [
                "nlu_qnli_lora_v1",
                "nlu_mrpc_lora_v1",
                "nlu_boolq_lora_v1",
                "nlu_sst2_lora_v1",
                "nlu_mnli_lora_v1"
            ]
            dataset = "nlu_qnli_mrpc_boolq_sst2_mnli"

        # === D: rotated by 3 (mrpc -> boolq -> sst2 -> mnli -> rte -> qnli) ===
        case "ablation_d_2":
            adapters = [
                "nlu_mrpc_lora_v1",
                "nlu_boolq_lora_v1"
            ]
            dataset = "nlu_mrpc_boolq"
        case "ablation_d_3":
            adapters = [
                "nlu_mrpc_lora_v1",
                "nlu_boolq_lora_v1",
                "nlu_sst2_lora_v1"
            ]
            dataset = "nlu_mrpc_boolq_sst2"
        case "ablation_d_4":
            adapters = [
                "nlu_mrpc_lora_v1",
                "nlu_boolq_lora_v1",
                "nlu_sst2_lora_v1",
                "nlu_mnli_lora_v1"
            ]
            dataset = "nlu_mrpc_boolq_sst2_mnli"
        case "ablation_d_5":
            adapters = [
                "nlu_mrpc_lora_v1",
                "nlu_boolq_lora_v1",
                "nlu_sst2_lora_v1",
                "nlu_mnli_lora_v1",
                "nlu_rte_lora_v1"
            ]
            dataset = "nlu_mrpc_boolq_sst2_mnli_rte"

        # === E: rotated by 4 (boolq -> sst2 -> mnli -> rte -> qnli -> mrpc) ===
        case "ablation_e_2":
            adapters = [
                "nlu_boolq_lora_v1",
                "nlu_sst2_lora_v1"
            ]
            dataset = "nlu_boolq_sst2"
        case "ablation_e_3":
            adapters = [
                "nlu_boolq_lora_v1",
                "nlu_sst2_lora_v1",
                "nlu_mnli_lora_v1"
            ]
            dataset = "nlu_boolq_sst2_mnli"
        case "ablation_e_4":
            adapters = [
                "nlu_boolq_lora_v1",
                "nlu_sst2_lora_v1",
                "nlu_mnli_lora_v1",
                "nlu_rte_lora_v1"
            ]
            dataset = "nlu_boolq_sst2_mnli_rte"
        case "ablation_e_5":
            adapters = [
                "nlu_boolq_lora_v1",
                "nlu_sst2_lora_v1",
                "nlu_mnli_lora_v1",
                "nlu_rte_lora_v1",
                "nlu_qnli_lora_v1"
            ]
            dataset = "nlu_boolq_sst2_mnli_rte_qnli"

        # === F: rotated by 5 (sst2 -> mnli -> rte -> qnli -> mrpc -> boolq) ===
        case "ablation_f_2":
            adapters = [
                "nlu_sst2_lora_v1",
                "nlu_mnli_lora_v1"
            ]
            dataset = "nlu_sst2_mnli"
        case "ablation_f_3":
            adapters = [
                "nlu_sst2_lora_v1",
                "nlu_mnli_lora_v1",
                "nlu_rte_lora_v1"
            ]
            dataset = "nlu_sst2_mnli_rte"
        case "ablation_f_4":
            adapters = [
                "nlu_sst2_lora_v1",
                "nlu_mnli_lora_v1",
                "nlu_rte_lora_v1",
                "nlu_qnli_lora_v1"
            ]
            dataset = "nlu_sst2_mnli_rte_qnli"
        case "ablation_f_5":
            adapters = [
                "nlu_sst2_lora_v1",
                "nlu_mnli_lora_v1",
                "nlu_rte_lora_v1",
                "nlu_qnli_lora_v1",
                "nlu_mrpc_lora_v1"
            ]
            dataset = "nlu_sst2_mnli_rte_qnli_mrpc"

    return adapters, dataset


def test_scenario(scenario: str, model, tokenizer) -> bool:
    _, dataset_name = get_adapters_datasets(scenario)
    dataset = get_dataset(dataset_name)
    results = None
    if "nlg_" in scenario:
        results, _ = evaluate_by_rouge(model, tokenizer, dataset["qa_test"])
    elif "ablation_" in scenario:
        evaluator = ModelPerformanceEvaluator(model, tokenizer, few_shot=0, verbose=True)
        results = evaluator.evaluate(execute=list(dataset_name.replace("nlu_", "").split("_")))
        acc_scores = [value for key, value in results.items() if key.endswith("_acc_score")]
        average_acc_score = sum(acc_scores) / len(acc_scores)
        results["summary"] = average_acc_score
    else:
        tasks = ["commonsense_qa", "mathqa", "logiqa"] if "qa_" in scenario else ["mrpc", "rte", "sst2"]
        evaluator = ModelPerformanceEvaluator(model, tokenizer, few_shot=0, verbose=True)
        results = evaluator.evaluate(execute=tasks)
        acc_scores = [value for key, value in results.items() if key.endswith("_acc_score")]
        average_acc_score = sum(acc_scores) / len(acc_scores)
        results["summary"] = average_acc_score
    print(f"Scenario: {scenario}")
    print(results)
    print("-" * 50)
    return results
