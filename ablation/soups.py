import os
import glob
import json
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
from math import floor
import numpy as np

# Helper to display DataFrame nicely in the notebook UI
try:
    from caas_jupyter_tools import display_dataframe_to_user
except Exception:
    display_dataframe_to_user = None

# Search for jsonl files
search_paths = [os.getcwd()]
jsonl_files = []
for p in search_paths:
    jsonl_files.extend(glob.glob(os.path.join(p, "*.jsonl")))

rows = []
if jsonl_files:
    for f in jsonl_files:
        with open(f, "r") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line.replace("'", '"'))  # try replace single quotes if present
                except json.JSONDecodeError:
                    # try eval as fallback (not ideal but sometimes JSONL uses single quotes)
                    try:
                        obj = eval(line)
                    except Exception as e:
                        print(f"Skipping line due to parse error in {f}: {e}")
                        continue
                # flatten
                base = {
                    "source_file": os.path.basename(f),
                    "timestamp": obj.get("timestamp"),
                    "step": obj.get("step"),
                    "epoch": obj.get("epoch"),
                }
                content = obj.get("content", {})
                # ensure content keys are strings and values numeric
                for k, v in content.items():
                    base[k] = v
                rows.append(base)
else:
    # No files found — create sample data from the example you provided.
    print("No .jsonl files found in working directories. Generating sample dataset based on your example.")
    # We'll simulate 40 timesteps across epochs 0..3 for two "files" (veraA and veraB)
    rng = np.random.default_rng(12345)
    keys = [
        "qa_dflt_mmlu_stem_lora_v1_veraA",
        "nlu_rte_lora_v1_veraA",
        "nlu_sst2_lora_v1_veraA",
        "qa_dflt_mmlu_stem_lora_v1_veraB",
        "nlu_rte_lora_v1_veraB",
        "nlu_sst2_lora_v1_veraB",
    ]
    base_vals = {
        "qa_dflt_mmlu_stem_lora_v1_veraA": 0.95,
        "nlu_rte_lora_v1_veraA": 1.08,
        "nlu_sst2_lora_v1_veraA": 0.90,
        "qa_dflt_mmlu_stem_lora_v1_veraB": 0.93,
        "nlu_rte_lora_v1_veraB": 0.95,
        "nlu_sst2_lora_v1_veraB": 0.92,
    }
    # create 40 records
    for i in range(40):
        step = 10000 + i * 1000
        epoch = float(floor(i / 10))  # epochs 0,1,2,3 repeating
        ts = datetime(2025, 9, 20, 13, 0, 0) + pd.Timedelta(seconds=i * 10)
        content = {}
        for k in keys:
            # small random walk / noise around base
            noise = rng.normal(scale=0.02)
            trend = (i / 2000) * (0.005 if "veraA" in k else 0.003)
            val = base_vals[k] + noise + trend
            content[k] = float(round(val, 6))
        row = {
            "source_file": "sample_generated.jsonl",
            "timestamp": ts.isoformat(sep=' '),
            "step": step,
            "epoch": epoch,
        }
        for k, v in content.items():
            row[k] = v
        rows.append(row)

# Create DataFrame
if not rows:
    raise RuntimeError("No data rows parsed or generated.")

df = pd.DataFrame(rows)
# Ensure step and epoch numeric
df["step"] = pd.to_numeric(df["step"], errors="coerce")
df["epoch"] = pd.to_numeric(df["epoch"], errors="coerce")

# Reorder columns: meta first, then sorted content keys
meta_cols = ["source_file", "timestamp", "step", "epoch"]
content_cols = [c for c in df.columns if c not in meta_cols]
content_cols = sorted(content_cols)
df = df[meta_cols + content_cols]

# Display first rows to the user if possible
if display_dataframe_to_user:
    display_dataframe_to_user("Parsed JSONL (first 200 rows)", df.head(200))
else:
    print("First 10 rows of parsed data:")
    print(df.head(10).to_string(index=False))

# Melt to long format for plotting
long = df.melt(id_vars=["source_file", "timestamp", "step", "epoch"], value_vars=content_cols,
               var_name="metric", value_name="value")
# Drop NaNs
long = long.dropna(subset=["value", "step"])

# Plot 1: vs step
plt.figure(figsize=(10, 6))
for metric, group in long.groupby("metric"):
    g = group.sort_values("step")
    plt.plot(g["step"].values, g["value"].values, label=metric)
plt.xlabel("step")
plt.ylabel("value")
plt.title("Metrics vs Step — one line per content key")
plt.legend(fontsize="small", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plot_step_path = "plot_by_step.png"
plt.savefig(plot_step_path, dpi=150)
plt.show()

# Plot 2: vs epoch (aggregate by epoch -> mean per metric)
agg = long.groupby(["epoch", "metric"], as_index=False)["value"].mean()
plt.figure(figsize=(10, 6))
for metric, group in agg.groupby("metric"):
    g = group.sort_values("epoch")
    plt.plot(g["epoch"].values, g["value"].values, label=metric, marker='o')
plt.xlabel("epoch")
plt.ylabel("mean value (per epoch)")
plt.title("Metrics vs Epoch (epoch-averaged) — one line per content key")
plt.legend(fontsize="small", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plot_epoch_path = "plot_by_epoch.png"
plt.savefig(plot_epoch_path, dpi=150)
plt.show()

print(f"Saved plots to:\n - {plot_step_path}\n - {plot_epoch_path}")

# Save combined DataFrame for download
csv_path = "combined_parsed_data.csv"
df.to_csv(csv_path, index=False)
print(f"Saved combined parsed data to: {csv_path}")
