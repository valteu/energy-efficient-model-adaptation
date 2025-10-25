import pandas as pd
import json

# Load the JSONL file
input_file = "/sc/projects/sci-herbrich/chair/lora-bp/jobs/valentin-evaluation/ood/results/lm_eval_results_all.jsonl"
output_file = "lm_eval_results.csv"

# Read line-delimited JSON
records = []
with open(input_file, "r") as f:
    for line in f:
        data = json.loads(line)
        # Flatten "results" into the top-level dictionary
        flattened = {"model": data["model"], **data["results"]}
        records.append(flattened)

# Convert to DataFrame
df = pd.DataFrame(records)

# Save as CSV
df.to_csv(output_file, index=False)

print(f"CSV saved to {output_file}")
