import json
import pandas as pd

with open("/sc/projects/sci-herbrich/chair/lora-bp/tunepare/adapter_pool/balanced_rocstories_math_grid_dare_ties/experiment_config.json", "r") as f:
    data = json.load(f)

scores = data["scores"]

rows = []
cols = []
values = []

for key, value in scores.items():
    row_str, col_str = key.split('_')
    row = round(float(row_str), 2)
    col = round(float(col_str), 2)

    rows.append(row)
    cols.append(col)
    values.append(value)

unique_rows = sorted(list(set(rows)))
unique_cols = sorted(list(set(cols)))

matrix = pd.DataFrame(index=unique_rows, columns=unique_cols, dtype=float)

for i, (row, col, val) in enumerate(zip(rows, cols, values)):
    matrix.loc[row, col] = val

matrix.to_csv('matrix_output.csv')

print("Matrix shape:", matrix.shape)
print("\nFirst few rows and columns:")
print(matrix.iloc[:5, :5])
print("\nCSV saved as 'matrix_output.csv'")
print(f"Rows (index): {len(unique_rows)} values from {min(unique_rows)} to {max(unique_rows)}")
print(f"Columns: {len(unique_cols)} values from {min(unique_cols)} to {max(unique_cols)}")
