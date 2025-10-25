import json
from peft import PeftModel
from tp_helper import ModelConfig, get_dataset, get_adapter_pool_path


def inference(question: str, model, tokenizer) -> dict:
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(chat, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=100)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    return answer.split()[-1]


def prompt():
    model_config = ModelConfig()
    model = model_config.get_model()
    model = PeftModel.from_pretrained(model, get_adapter_pool_path() / "nlu_civil_comments_toxicity_lora_v1")
    tokenizer = model_config.get_tokenizer()
    
    model.eval()
    dataset = get_dataset("nlu_civil_comments_toxicity")["qa_validation"]
    results = []
    correct_count = 0

    for item in dataset:
        question = item["question"]
        answer = item["answer"]
        result = inference(question, model, tokenizer)
        
        print(result)

        if answer in result:
            correct_count += 1

        result_dictionary = {**item, "generated_answer": result}
        results.append(result_dictionary)

    print(f"Correct answers: {correct_count}/{len(dataset)}")
    
    with open("prompt_results.json", "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    prompt()
