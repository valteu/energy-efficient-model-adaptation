import json
import pandas as pd
import matplotlib.pyplot as plt
from tp_helper import get_adapter_path


def extract_score_from_log(log: dict):
    eval_type = log.get("type", "info")
    eval_content = log.get("content", {})
    if eval_type == "mc":
        return eval_content.get("accuracy", 0)
    elif eval_type == "rouge":
        return eval_content.get("rougeL", {}).get("fmeasure", 0)
    else:
        raise ValueError(f"Unknown evaluation type: {eval_type}")


def get_best_adapter_step(adapter_name: str):
    adapter_path = get_adapter_path() / adapter_name
    with open(adapter_path / "experiment_config.json", "r") as f:
        logs = json.load(f).get("logs", {})
    log_types = list(set([log.get("type", "info") for log in logs]))
    eval_type = "mc" if "mc" in log_types else "rouge"
    best_step = None
    best_score = 0
    for log in logs:
        if log.get("type", "info") == eval_type:
            score = extract_score_from_log(log)
            if best_step is None or score > best_score:
                best_step = log["step"]
                best_score = score
    return best_step, best_score, logs


def get_category(adapter_name: str):
    if adapter_name.startswith("nlu"):
        return "nlu"
    elif adapter_name.startswith("nlg"):
        return "nlg"
    elif adapter_name.startswith("qa"):
        return "qa"
    else:
        return "other"


def main():
    data = []
    adapter_path = get_adapter_path()
    for adapter in adapter_path.glob("*"):
        adapter_name = adapter.name
        print(f"Processing adapter: {adapter_name}")
        try:
            best_step, best_score, logs = get_best_adapter_step(adapter_name)
            score_step_0 = extract_score_from_log(logs[0])
            category = get_category(adapter_name)
            data.append({
                "adapter": adapter_name.replace("_lora_v1", "").replace("qa_", "").replace("nlu_", "").replace("nlg_", ""),
                "score_step_0": score_step_0,
                "score_best": best_score,
                "gain": best_score - score_step_0,
                "category": category
            })
        except Exception as e:
            print(f"Error processing adapter {adapter_name}: {e}")

    df = pd.DataFrame(data)
    print(df)

    # ---------- Scatter Plot ----------
    colors = {"nlu": "blue", "nlg": "green", "qa": "red", "other": "gray"}
    plt.figure(figsize=(8, 6))
    for category, group in df.groupby("category"):
        plt.scatter(
            group["score_step_0"], group["score_best"],
            label=category, color=colors.get(category, "black")
        )
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel("Score at Step 0")
    plt.ylabel("Score at Best Step")
    plt.title("Adapter Performance (Scatter)")
    plt.legend(title="Category")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("scatterplot.png")

    # ---------- Stacked Bar Plot ----------
    df_sorted = df.sort_values("score_best", ascending=False).reset_index(drop=True)
    x_labels = df_sorted["adapter"]
    bar_colors = [colors.get(cat, "black") for cat in df_sorted["category"]]

    plt.figure(figsize=(10, 6))
    bar1 = plt.bar(
        x_labels, df_sorted["score_step_0"],
        color=bar_colors, label="Step 0"
    )
    bar2 = plt.bar(
        x_labels, df_sorted["gain"],
        bottom=df_sorted["score_step_0"],
        color="lightgray", label="Gain"
    )
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Score")
    plt.title("Performance Gain per Adapter (Stacked Bar)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("barplot.png")


if __name__ == "__main__":
    main()
