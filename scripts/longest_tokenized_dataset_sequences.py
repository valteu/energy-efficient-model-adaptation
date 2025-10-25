import json
from datasets import Dataset

from tp_helper import get_dataset, get_dataset_path, ModelConfig, tokenize_dataset, reformat_qa_dataset_to_chat_format


def get_max_sequence_length(split: str):
    model_config = ModelConfig()
    tokenizer = model_config.get_tokenizer()

    formatted_split = reformat_qa_dataset_to_chat_format(split)
    split_tokenized = tokenize_dataset(formatted_split, tokenizer)
    return max([len(row["input_ids"]) for row in split_tokenized])


def iterate_over_datasets_for_maximal_tokens():
    dataset_names = [name for name in get_dataset_path().iterdir() if name.is_dir()]
    longest_sequences = {
        "questions": {},
        "answers": {}
    }

    for name in dataset_names:
        name = name.name
        dataset = get_dataset(name)

        qa_splits = ["qa_train", "qa_test", "qa_validation"]
        max_tokens_per_dataset_answer = {}
        max_tokens_per_dataset_question = {}

        for split_name in qa_splits:
            split = dataset[split_name]
            split_questions = Dataset.from_list([{"question": row["question"], "answer": ""} for row in split])
            split_answers = Dataset.from_list([{"question": "", "answer": row["answer"]} for row in split])

            max_tokens_per_dataset_question[split_name] = get_max_sequence_length(split_questions)
            max_tokens_per_dataset_answer[split_name] = get_max_sequence_length(split_answers)

        longest_sequences["questions"][name] = max_tokens_per_dataset_question
        longest_sequences["answers"][name] = max_tokens_per_dataset_answer

    maximal_question_tokens = max([max(list(el.values())) for el in longest_sequences["questions"].values()])
    maximal_answer_tokens = max([max(list(el.values())) for el in longest_sequences["answers"].values()])

    with open(get_dataset_path() / "maximal_tokens_per_dataset.json", 'w') as f:
        json.dump(longest_sequences, f)

    return maximal_question_tokens, maximal_answer_tokens