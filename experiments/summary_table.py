import pandas as pd

SUBSCENARIO = 0

BASELINE_ORDER = [
    "basemodel",
    "Task FFT",
    "Task LoRA",
    "Mixed FFT",
    "Mixed LoRA",
]

OTHER_ORDER = [
    "svd",
    "svd_ng",
    "linear",
    "linear_ng",
    "cat",
    "cat_ng",
    "dare_linear",
    "dare_linear_ng",
    "magnitude_prune",
    "magnitude_prune_ng",
    "dare_ties",
    "dare_ties_ng",
    "ties",
    "ties_ng",
    "lego",
    "lego_ng",
    "lora_hub",
    "lora_soups",
    "veraA_soups",
    "veraB_soups",
    "vera_soups"
]

METHOD_NAME_MAP = {
    "svd": "SVD",
    "svd_ng": "SVD-NG",
    "linear": "Linear",
    "linear_ng": "Linear-NG",
    "cat": "CAT",
    "cat_ng": "CAT-NG",
    "dare_linear": "DARE-Linear",
    "dare_linear_ng": "DARE-Linear-NG",
    "magnitude_prune": "Magnitude-Prune",
    "magnitude_prune_ng": "Magnitude-Prune-NG",
    "dare_ties": "DARE-TIES",
    "dare_ties_ng": "DARE-TIES-NG",
    "ties": "TIES",
    "ties_ng": "TIES-NG",
    "lego": "LoRA-LEGO",
    "lego_ng": "LoRA-LEGO-NG",
    "lora_hub": "LoraHub",
    "lora_soups": "LoRA-Soups",
    "veraA_soups": "VeRA-A-Soups",
    "veraB_soups": "VeRA-B-Soups",
    "vera_soups": "VeRA-Soups",
}

# Read the merged CSV
df = pd.read_csv('merged_results.csv')

# Convert energy from J to kJ (divide by 1000)
df['qa_energy'] = df['qa_energy'] / 1000
df['nlu_energy'] = df['nlu_energy'] / 1000
df['nlg_energy'] = df['nlg_energy'] / 1000

# Calculate min and max energy across all three task energies (now in kJ)
df['min_energy'] = df[['qa_energy', 'nlu_energy', 'nlg_energy']].min(axis=1)
df['max_energy'] = df[['qa_energy', 'nlu_energy', 'nlg_energy']].max(axis=1)

# Filter for baseline and the specified subscenario
df_filtered = df[df['subscenario_label'].isin(['baseline', str(SUBSCENARIO)])].copy()

# Apply method name mapping
df_filtered['model'] = df_filtered['model'].map(lambda x: METHOD_NAME_MAP.get(x, x))


def format_mean_std(mean_val, std_val):
    """Format value as mean (std)"""
    if pd.isna(mean_val):
        return '-'
    if pd.isna(std_val):
        std_val = 0
    return f"{mean_val:.2f} ({std_val:.2f})"


def format_value(val):
    """Format value without std and without decimal precision"""
    if pd.isna(val):
        return '-'
    return f"{round(val, 2)}"


# Define metric columns in order (now including avg and energy columns)
metric_columns = [
    ('qa_avg', 'qa_avg_std'),
    ('nlu_avg', 'nlu_avg_std'),
    ('nlg_avg', 'nlg_avg_std'),
]

# Create formatted dataframe
formatted_data = []

for _, row in df_filtered.iterrows():
    formatted_row = {'Method': row['model'], 'Subscenario': row['subscenario_label']}

    for mean_col, std_col in metric_columns:
        col_name = mean_col.replace('_', ' ').title()
        formatted_row[col_name] = format_mean_std(row[mean_col], row[std_col])

    # Add min and max energy columns (no std for these)
    formatted_row['Min Energy'] = format_value(row['min_energy'])
    formatted_row['Max Energy'] = format_value(row['max_energy'])

    formatted_data.append(formatted_row)

df_formatted = pd.DataFrame(formatted_data)

# Create ordering for sorting
all_methods_order = BASELINE_ORDER + OTHER_ORDER
method_order_map = {method: i for i, method in enumerate(all_methods_order)}

# Add order column for sorting
df_formatted['_order'] = df_formatted['Method'].map(lambda x: method_order_map.get(x, 999))

# Sort by subscenario (baseline first) and then by method order
df_formatted['_subscenario_order'] = df_formatted['Subscenario'].map(
    lambda x: 0 if x == 'baseline' else 1
)
df_formatted = df_formatted.sort_values(['_subscenario_order', '_order'])

# Drop helper columns
df_formatted = df_formatted.drop(columns=['_order', '_subscenario_order', 'Subscenario'])
# remove Methods
methods_to_remove = [
    "DARE-TIES", "DARE-TIES-NG", "Magnitude-Prune", "Magnitude-Prune-NG", "VeRA-A-Soups (Ours)", "VeRA-B-Soups (Ours)",
    "SVD-NG", "Linear-NG", "CAT-NG", "DARE-Linear-NG", "LoRA-LEGO-NG", "TIES-NG",
]

# Generate LaTeX table
latex_table = df_formatted.to_latex(
    index=False,
    escape=False,
    column_format='l' + 'c' * (len(df_formatted.columns) - 3) + "r" * 2,
    caption=f'Results for Baseline and Subscenario {SUBSCENARIO}',
    label=f'tab:pool_merging_{SUBSCENARIO}'
)

# Save to file
with open('results_table.tex', 'w') as f:
    f.write(latex_table)

print(f"LaTeX table generated successfully!")
print(f"\nTable includes baseline and subscenario {SUBSCENARIO}")
print(f"Number of rows: {len(df_formatted)}")
print(f"\nPreview:")
print(df_formatted.to_string(index=False))
print(f"\nLaTeX table saved to 'results_table.tex'")
