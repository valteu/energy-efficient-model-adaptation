import pandas as pd
import re

# Read the three CSV files
df_qa = pd.read_csv('experiments/csvs/result/result_qa.csv')
df_nlu = pd.read_csv('experiments/csvs/result/result_nlu.csv')
df_nlg = pd.read_csv('experiments/csvs/result/result_nlg.csv')


def normalize_model_name(model_name):
    if re.match(r'(nlu|qa|nlg)_lora_v1', model_name):
        return 'Mixed LoRA'
    elif re.match(r'(nlu|qa|nlg)_ff_v1', model_name):
        return 'Mixed FFT'
    return model_name


def extract_subscenario(subscenario):
    """
    Extract the subscenario label:
    - 'baseline' stays as 'baseline'
    - '{taskname}_{number}' becomes just '{number}'
    """
    if subscenario == 'baseline':
        return 'baseline'

    # Extract number from patterns like 'nlg_0', 'nlu_1', 'qa_2', etc.
    match = re.search(r'_(\d+)$', subscenario)
    if match:
        return match.group(1)

    return subscenario


# Normalize model names and extract subscenario labels for all dataframes
df_qa['model'] = df_qa['model'].apply(normalize_model_name)
df_qa['subscenario_label'] = df_qa['subscenario'].apply(extract_subscenario)

df_nlu['model'] = df_nlu['model'].apply(normalize_model_name)
df_nlu['subscenario_label'] = df_nlu['subscenario'].apply(extract_subscenario)

df_nlg['model'] = df_nlg['model'].apply(normalize_model_name)
df_nlg['subscenario_label'] = df_nlg['subscenario'].apply(extract_subscenario)

# Rename summary and final_energy columns with task name prefix
# energy_train,energy_eval,
df_qa = df_qa.rename(columns={
    'summary': 'qa_avg',
    'summary_std': 'qa_avg_std',
    'final_energy': 'qa_energy',
    'final_energy_std': 'qa_energy_std',
    'energy_train': 'qa_train_energy',
    'energy_eval': 'qa_eval_energy'
})

df_nlu = df_nlu.rename(columns={
    'summary': 'nlu_avg',
    'summary_std': 'nlu_avg_std',
    'final_energy': 'nlu_energy',
    'final_energy_std': 'nlu_energy_std',
    'energy_train': 'nlu_train_energy',
    'energy_eval': 'nlu_eval_energy'
})

df_nlg = df_nlg.rename(columns={
    'summary': 'nlg_avg',
    'summary_std': 'nlg_avg_std',
    'final_energy': 'nlg_energy',
    'final_energy_std': 'nlg_energy_std',
    'energy_train': 'nlg_train_energy',
    'energy_eval': 'nlg_eval_energy'
})

# Select relevant columns for each dataset
qa_cols = ['model', 'subscenario_label',
           'qa_avg', 'qa_avg_std', 'qa_energy', 'qa_energy_std', 'qa_train_energy', 'qa_eval_energy',
           'commonsense_qa', 'commonsense_qa_std',
           'logiqa', 'logiqa_std', 'mathqa', 'mathqa_std']

nlu_cols = ['model', 'subscenario_label',
            'nlu_avg', 'nlu_avg_std', 'nlu_energy', 'nlu_energy_std', 'nlu_train_energy', 'nlu_eval_energy',
            'mrpc', 'mrpc_std',
            'rte', 'rte_std', 'sst2', 'sst2_std']

nlg_cols = ['model', 'subscenario_label',
            'nlg_avg', 'nlg_avg_std', 'nlg_energy', 'nlg_energy_std', 'nlg_train_energy', 'nlg_eval_energy',
            'samsum', 'samsum_std',
            'e2e_nlg', 'e2e_nlg_std', 'web_nlg', 'web_nlg_std']

df_qa_filtered = df_qa[qa_cols]
df_nlu_filtered = df_nlu[nlu_cols]
df_nlg_filtered = df_nlg[nlg_cols]

# Merge all three dataframes on 'model' and 'subscenario_label'
merged_df = df_qa_filtered.merge(
    df_nlu_filtered,
    on=['model', 'subscenario_label'],
    how='outer'
)

merged_df = merged_df.merge(
    df_nlg_filtered,
    on=['model', 'subscenario_label'],
    how='outer'
)

# Group by model and subscenario_label to merge rows with same model names
# This handles cases where different task-specific models are normalized to the same name
merged_df = merged_df.groupby(['model', 'subscenario_label'], as_index=False).first()

# Sort by model and subscenario_label for better readability
merged_df = merged_df.sort_values(['model', 'subscenario_label']).reset_index(drop=True)

# Save the merged dataframe
merged_df.to_csv('merged_results.csv', index=False)

print("Merged CSV created successfully!")
print(f"\nShape of merged dataframe: {merged_df.shape}")
print("\nFirst few rows:")
print(merged_df.head(10))
print(f"\nUnique models: {merged_df['model'].unique()}")
print(f"\nUnique subscenario labels: {sorted(merged_df['subscenario_label'].unique())}")
print(f"\nColumns: {list(merged_df.columns)}")
