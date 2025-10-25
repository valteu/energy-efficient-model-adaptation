import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

with open('soups_weights_lora_soups____merging_datasets_unbalanced_merged_nlg_math_rocstory_titles_0_001_one.json', 'r') as f:
    data = json.load(f)

rows = []
for model_name, layers in data.items():
    for key, value in layers.items():
        parts = key.split('.')
        layer = int(parts[2])
        block = parts[3]
        proj = parts[4]
        rows.append({
            "model": model_name,
            "layer": layer,
            "block": block,
            "proj": proj,
            "value": value
        })

df = pd.DataFrame(rows)
print("Rocstories: ", df[df["model"] == "nlg_rocstories_title_answer_generation_lora_v1"]['value'].mean())
print("Math: ", df[df["model"] == "qa_mmlu_elementary_mathematics_lora_v1"]['value'].mean())

proj_order = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']

plt.figure(figsize=(10, 6))

# Create the boxplot
box = sns.boxplot(
    data=df,
    x="proj",
    y="value",
    hue="model",
    order=proj_order,
    showmeans=True,
    meanprops={
        "marker": "o",
        "markerfacecolor": "white",
        "markeredgecolor": "black",
        "markersize": 6
    }
)

plt.title("Distribution of LoRA importance per projection and model")

# Axis labels
plt.xlabel("Projection Type")
plt.ylabel("LoRA Weight Importance")
plt.xticks(rotation=45)

plt.legend(title="Model", loc="upper right")

plt.tight_layout()
plt.savefig("lora_weights_boxplot.png")


df["full_key"] = df["layer"].astype(str) + "." + df["block"] + "." + df["proj"]

df = df.sort_values(by=["layer", "block", "proj"])
df = df.reset_index(drop=True)

plt.figure(figsize=(16, 6))
sns.lineplot(data=df, x="full_key", y="value", hue="model", marker="o")
plt.title("LoRA weight importance per projection path")
plt.xlabel("Projection key (layer.block.proj)")
plt.ylabel("Importance")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig("lora_weights_lineplot.png")
