import pandas as pd
import numpy as np

INPUT_CSV = "merged_results.csv"
OUTPUT_TEX = "energy_table.tex"

SCENARIOS_TO_INCLUDE = ['baseline', '0', '1', '2', '3']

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

# mapping from model_id to pretty name (keep / extend as needed)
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
    # add more mappings if needed
}

# ---------------------------
# Load data
# ---------------------------
df = pd.read_csv(INPUT_CSV)

# Sanity check: ensure the columns we need exist
required_columns = [
    'model', 'subscenario_label',
    # per-target total energies (these may or may not be present depending on your CSV schema)
    'qa_energy', 'nlu_energy', 'nlg_energy',
    # training/eval splits (per target) as requested
    'qa_train_energy', 'qa_eval_energy',
    'nlu_train_energy', 'nlu_eval_energy',
    'nlg_train_energy', 'nlg_eval_energy',
]
missing = [c for c in required_columns if c not in df.columns]
if missing:
    raise ValueError(f"Input CSV is missing required columns: {missing}")

# ---------------------------
# Filter scenarios
# ---------------------------
df_filtered = df[df['subscenario_label'].isin(SCENARIOS_TO_INCLUDE)].copy()

# ---------------------------
# Convert energies from J to kJ
# ---------------------------
energy_cols = [
    'qa_energy', 'nlu_energy', 'nlg_energy',
    'qa_train_energy', 'qa_eval_energy',
    'nlu_train_energy', 'nlu_eval_energy',
    'nlg_train_energy', 'nlg_eval_energy',
]
# convert safely (if some are already in kJ, ensure consistent units)
for c in energy_cols:
    df_filtered[c] = pd.to_numeric(df_filtered[c], errors='coerce') / 1000.0  # J -> kJ

# ---------------------------
# Per-row aggregates (per subscenario row)
# ---------------------------
# total energy per row (sum of per-target total energies)
df_filtered['total_energy_kJ'] = df_filtered[['qa_energy', 'nlu_energy', 'nlg_energy']].sum(axis=1, skipna=True)

# also compute per-row min and max across the three target energies (like your original)
df_filtered['min_energy_kJ_row'] = df_filtered[['qa_energy', 'nlu_energy', 'nlg_energy']].min(axis=1, skipna=True)
df_filtered['max_energy_kJ_row'] = df_filtered[['qa_energy', 'nlu_energy', 'nlg_energy']].max(axis=1, skipna=True)

# compute training vs eval total per row (sum across targets)
df_filtered['total_train_kJ'] = df_filtered[['qa_train_energy', 'nlu_train_energy', 'nlg_train_energy']].sum(axis=1, skipna=True)
df_filtered['total_eval_kJ'] = df_filtered[['qa_eval_energy', 'nlu_eval_energy', 'nlg_eval_energy']].sum(axis=1, skipna=True)

# guard: if both NaN -> treat as NaN
df_filtered.loc[df_filtered[['total_train_kJ', 'total_eval_kJ']].isna().all(axis=1), ['total_train_kJ', 'total_eval_kJ']] = np.nan

# ---------------------------
# Aggregate across subscenarios per model
# ---------------------------
group = df_filtered.groupby('model', as_index=False)

agg_df = group.agg(
    # energy across rows: report min of per-row min, max of per-row max, mean of total energy
    overall_min_energy_kJ=('min_energy_kJ_row', 'min'),
    overall_max_energy_kJ=('max_energy_kJ_row', 'max'),
    mean_energy_kJ=('total_energy_kJ', 'mean'),
    # train/eval aggregates: min, max, mean across rows
    min_train_kJ=('total_train_kJ', 'min'),
    max_train_kJ=('total_train_kJ', 'max'),
    mean_train_kJ=('total_train_kJ', 'mean'),
    min_eval_kJ=('total_eval_kJ', 'min'),
    max_eval_kJ=('total_eval_kJ', 'max'),
    mean_eval_kJ=('total_eval_kJ', 'mean'),
    # number of rows included (useful for debug)
    rows_count=('model', 'count')
)

# Compute mean validation fraction per model (mean over rows of eval / (train+eval))


def mean_validation_fraction(subdf):
    # filter only rows with any train+eval data
    tmp = subdf.copy()
    tmp['total_train_kJ'] = tmp['total_train_kJ'].astype(float)
    tmp['total_eval_kJ'] = tmp['total_eval_kJ'].astype(float)
    tmp['total_te'] = tmp['total_train_kJ'].fillna(0.0) + tmp['total_eval_kJ'].fillna(0.0)
    valid = tmp[tmp['total_te'] > 0]
    if len(valid) == 0:
        return np.nan
    return (valid['total_eval_kJ'] / valid['total_te']).mean()


# apply per-group
val_frac_series = df_filtered.groupby('model').apply(mean_validation_fraction).rename('mean_eval_fraction')
agg_df = agg_df.merge(val_frac_series.reset_index(), on='model', how='left')

# ---------------------------
# Formatting: display name and ordering
# ---------------------------
# Keep original model id for sorting
agg_df['model_id'] = agg_df['model']

# Map model_id to pretty display name
agg_df['Method'] = agg_df['model_id'].map(lambda x: METHOD_NAME_MAP.get(x, x))

# Create ordering map from BASELINE_ORDER + OTHER_ORDER (uses model IDs)
all_methods_order = BASELINE_ORDER + OTHER_ORDER
method_order_map = {method: i for i, method in enumerate(all_methods_order)}
# fallback high value for unknown
agg_df['_order'] = agg_df['model_id'].map(lambda x: method_order_map.get(x, 999))

# Sort
agg_df = agg_df.sort_values('_order').reset_index(drop=True)

# ---------------------------
# Keep / reorder columns for the exported table (remove Family col as requested)
# ---------------------------
out_df = agg_df[[
    'Method',
    'overall_min_energy_kJ', 'overall_max_energy_kJ', 'mean_energy_kJ',
    'min_train_kJ', 'max_train_kJ', 'mean_train_kJ',
    'min_eval_kJ', 'max_eval_kJ', 'mean_eval_kJ',
    'mean_eval_fraction',
    'rows_count'
]].copy()

# Rename columns to pretty labels
out_df = out_df.rename(columns={
    'overall_min_energy_kJ': 'Min Energy (kJ)',
    'overall_max_energy_kJ': 'Max Energy (kJ)',
    'mean_energy_kJ': 'Mean Energy (kJ)',
    # 'min_train_kJ': 'Min Train (kJ)',
    # 'max_train_kJ': 'Max Train (kJ)',
    'mean_train_kJ': 'Mean Train (kJ)',
    # 'min_eval_kJ': 'Min Eval (kJ)',
    # 'max_eval_kJ': 'Max Eval (kJ)',
    'mean_eval_kJ': 'Mean Eval (kJ)',
    'mean_eval_fraction': 'Mean Eval Fraction',
    'rows_count': 'Rows'
})
out_df = out_df[[
    'Method',
    'Min Energy (kJ)', 'Max Energy (kJ)', 'Mean Energy (kJ)',
    'Mean Train (kJ)',
    'Mean Eval (kJ)',
    'Mean Eval Fraction',
]]
# replace all NaN and 0.0 values with dash
out_df = out_df.replace({0.0: np.nan})
out_df = out_df.fillna('-')
# round all numeric values to 2 decimal places
out_df = out_df.applymap(lambda x: x if x == '-' else round(x, 2) if isinstance(x, (int, float)) else x)

# Round numeric columns for nicer output (NaNs remain)
num_cols = [c for c in out_df.columns if c != 'Method']
out_df[num_cols] = out_df[num_cols].round(2)

# ---------------------------
# Export LaTeX table
# ---------------------------
# Determine column format string: 1 left column (Method) + rest centered
col_count = len(out_df.columns)
column_format = 'l' + 'r' * (col_count - 1)
numeric_cols = out_df.select_dtypes(include=[np.number]).columns.tolist()

# optional: if you want zeros to show as '-' in the final table, convert them to NaN
# out_df[numeric_cols] = out_df[numeric_cols].replace(0.0, np.nan)

# round numeric columns to 2 decimals (keeps dtype numeric)
out_df[numeric_cols] = out_df[numeric_cols].round(2)

# Determine column format string: 1 left column (Method) + rest right aligned
col_count = len(out_df.columns)
column_format = 'l' + 'r' * (col_count - 1)

latex_table = out_df.to_latex(
    index=False,
    escape=False,
    column_format=column_format,
    float_format="%.2f",   # <- enforce 2 decimal places
    na_rep='-',           # <- show '-' for NaN
    caption="Energy summary (kJ) across baseline and subscenarios 0--3. Energies reported are aggregated across QA/NLU/NLG and across subscenarios.",
    label="tab:energy_summary"
)

with open(OUTPUT_TEX, 'w') as f:
    f.write(latex_table)

print(f"LaTeX energy table written to: {OUTPUT_TEX}")
