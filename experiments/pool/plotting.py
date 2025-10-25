from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

LOG_LIKELIHOOD_COLUMNS = ['sst2', 'mrpc', 'rte', 'MathQA', 'CommonsenseQA', 'LogiQA']

DATASET_LABELS = {
    'sst2': 'NLU: SST-2',
    'mrpc': 'NLU: MRPC',
    'rte': 'NLU: RTE',
    'SAMsum': 'NLG: SAMsum',
    'E2E NLG': 'NLG: E2E NLG',
    'WEB NLG': 'NLG: WEB NLG',
    'MathQA': 'QA: MathQA',
    'CommonsenseQA': 'QA: Commonsense\nQA',
    'LogiQA': 'QA: LogiQA',
    'nlg_rocstories_title_answer_generation': 'NLG: ROCStories\nTitle Answer Generation',
    'nlg_scruples_anecdotes_title_generation': 'NLG: Scruples Anecdotes\nTitle Generation',
    'nlu_civil_comments_insult': 'NLU: Civil\nComments Insult',
    'nlu_civil_comments_obscenity': 'NLU: Civil\nComments Obscenity',
    'nlu_civil_comments_severtoxicity': 'NLU: Civil Comments\nSevere Toxicity',
    'nlu_civil_comments_sexuallyexplicit': 'NLU: Civil Comments\nSexually Explicit',
    'nlu_civil_comments_threat': 'NLU: Civil\nComments Threat',
    'nlu_civil_comments_toxicity': 'NLU: Civil\nComments Toxicity',
    'nlu_imdb': 'NLU: IMDB\nSentiment',
    'nlu_yelp_polarity': 'NLU: Yelp\nPolarity',
    'nlu_sentiment140': 'NLU: Sentiment140',
    'qa_cosmoqa_answer_generation': 'QA: CosmoQA\nAnswer Generation',
    'qa_mmlu': 'QA: MMLU',
    'qa_mmlu_humanities': 'QA: MMLU\nHumanities',
    'qa_mmlu_other': 'QA: MMLU\nOther',
    'qa_mmlu_social_sciences': 'QA: MMLU\nSocial Sciences',
    'qa_mmlu_stem': 'QA: MMLU\nSTEM',
    'qa_mctaco_answer_generation_transient_stationary': 'QA: MCTACO\nAnswer Generation',
    'mnli': 'NLU: MNLI',
    'qnli': 'NLU: QNLI'
}

MODEL_LABELS = {
    'Base Model': 'Base Model',
    'sst2': 'NLU: SST-2',
    'mrpc': 'NLU: MRPC',
    'rte': 'NLU: RTE',
    'SAMsum': 'NLG: SAMsum',
    'E2E NLG': 'NLG: E2E NLG',
    'WEB NLG': 'NLG: WEB NLG',
    'MathQA': 'QA: MathQA',
    'CommonsenseQA': 'QA: Commonsense\nQA',
    'LogiQA': 'QA: LogiQA',
    'nlg_rocstories_title_answer_generation': 'NLG: ROCStories\nTitle Answer Generation',
    'nlg_scruples_anecdotes_title_generation': 'NLG: Scruples Anecdotes\nTitle Generation',
    'nlu_civil_comments_insult': 'NLU: Civil\nComments Insult',
    'nlu_civil_comments_obscenity': 'NLU: Civil\nComments Obscenity',
    'nlu_civil_comments_severtoxicity': 'NLU: Civil Comments\nSevere Toxicity',
    'nlu_civil_comments_sexuallyexplicit': 'NLU: Civil Comments\nSexually Explicit',
    'nlu_civil_comments_threat': 'NLU: Civil\nComments Threat',
    'nlu_civil_comments_toxicity': 'NLU: Civil\nComments Toxicity',
    'nlu_imdb': 'NLU: IMDB\nSentiment',
    'nlu_yelp_polarity': 'NLU: Yelp\nPolarity',
    'nlu_sentiment140': 'NLU: Sentiment140',
    'qa_cosmoqa_answer_generation': 'QA: CosmoQA\nAnswer Generation',
    'qa_mmlu': 'QA: MMLU',
    'qa_mmlu_humanities': 'QA: MMLU\nHumanities',
    'qa_mmlu_other': 'QA: MMLU\nOther',
    'qa_mmlu_social_sciences': 'QA: MMLU\nSocial Sciences',
    'qa_mmlu_stem': 'QA: MMLU\nSTEM',
    'qa_mctaco_answer_generation_transient_stationary': 'QA: MCTACO\nAnswer Generation',
    'mnli': 'NLU: MNLI',
    'qnli': 'NLU: QNLI'
}

# ---------------------
# (rest of your helper functions — kept as before, used as fallback)
# ---------------------


def _balanced_wrap(text, max_lines=2):
    words = text.split()
    n = len(words)
    if n <= 2:
        return text

    best_candidate = None

    def score_candidate(lines):
        lengths = [len(l) for l in lines]
        max_len = max(lengths)
        std = np.std(lengths)
        return (max_len, std, len(lines))

    for lines in range(2, min(max_lines, n) + 1):
        if lines == 2:
            for i in range(1, n):
                candidate = [' '.join(words[:i]), ' '.join(words[i:])]
                sc = score_candidate(candidate)
                if best_candidate is None or sc < best_candidate[0]:
                    best_candidate = (sc, candidate)
        elif lines == 3:
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    candidate = [' '.join(words[:i]), ' '.join(words[i:j]), ' '.join(words[j:])]
                    sc = score_candidate(candidate)
                    if best_candidate is None or sc < best_candidate[0]:
                        best_candidate = (sc, candidate)
        else:
            k = lines
            sizes = [n // k + (1 if x < (n % k) else 0) for x in range(k)]
            candidate = []
            idx = 0
            for s in sizes:
                candidate.append(' '.join(words[idx: idx + s]))
                idx += s
            sc = score_candidate(candidate)
            if best_candidate is None or sc < best_candidate[0]:
                best_candidate = (sc, candidate)

    if best_candidate is None:
        return text

    return '\n'.join(best_candidate[1])


def format_column_name(col_name):
    if col_name in ['sst2', 'mrpc', 'rte', 'SAMsum', 'E2E NLG', 'WEB NLG',
                    'MathQA', 'CommonsenseQA', 'LogiQA', 'mnli', 'qnli']:
        formatted = col_name
    elif col_name.startswith('nlg_'):
        name = col_name[4:].replace('_', ' ').title()
        formatted = f"NLG: {name}"
    elif col_name.startswith('nlu_'):
        name = col_name[4:].replace('_', ' ').title()
        formatted = f"NLU: {name}"
    elif col_name.startswith('qa_'):
        name = col_name[3:].replace('_', ' ').title()
        formatted = f"QA: {name}"
    else:
        formatted = col_name.replace('_', ' ').title()

    words = formatted.split()
    if len(words) <= 2:
        return formatted

    wrapped = _balanced_wrap(formatted, max_lines=3)
    return wrapped


def format_row_name(row_name):
    return format_column_name(row_name)


def get_color_for_value(value, base_value, min_val, max_val, color_type='log_likelihood'):
    if pd.isna(value):
        return np.array([1.0, 1.0, 1.0])

    if color_type == 'log_likelihood':
        high_color = np.array([0x57, 0xbb, 0x8a]) / 255.0
        mid_color = np.array([1.0, 1.0, 1.0])
        low_color = np.array([0xe6, 0x7c, 0x73]) / 255.0
    else:
        high_color = np.array([0x3c, 0x78, 0xd8]) / 255.0
        mid_color = np.array([1.0, 1.0, 1.0])
        low_color = np.array([0xc2, 0x7b, 0xa0]) / 255.0

    if value > base_value:
        if max_val - base_value > 1e-8:
            t = (value - base_value) / (max_val - base_value)
        else:
            t = 0
        color = (1 - t) * mid_color + t * high_color
    else:
        if base_value - min_val > 1e-8:
            t = (base_value - value) / (base_value - min_val)
        else:
            t = 0
        color = (1 - t) * mid_color + t * low_color

    return color


# ---------------------
# Helper to get mapped label (use mapping first, then fallback formatting)
# ---------------------
def get_mapped_label(original_name, mapping_dict, fallback_fn):
    """
    original_name: the raw name from CSV
    mapping_dict: dict mapping raw_name -> desired label (can contain '\n')
    fallback_fn: function(original_name) -> label when not in mapping
    """
    if original_name in mapping_dict:
        return mapping_dict[original_name]
    # try lowercase match to be a bit more flexible
    lower_map = {k.lower(): v for k, v in mapping_dict.items()}
    if original_name.lower() in lower_map:
        return lower_map[original_name.lower()]
    return fallback_fn(original_name)


def create_heatmap(csv_path, output_prefix='evaluation_matrix'):
    """Create a formatted heatmap with conditional coloring."""
    # Load data
    df = pd.read_csv(csv_path, index_col=0)

    # Save original names (we need them to determine metric types)
    original_index = list(df.index)
    original_columns = list(df.columns)

    # Apply manual mappings for model (rows) and dataset (columns) labels
    print(original_index)
    print(original_columns)
    df.index = [get_mapped_label(orig, MODEL_LABELS, format_row_name) for orig in original_index]
    df.columns = [get_mapped_label(orig, DATASET_LABELS, format_column_name) for orig in original_columns]

    # Round to 2 decimal places
    df = df.round(2)

    # Identify base model row
    base_model_idx = 0  # First row is base model

    # Determine column groups and their evaluation methods
    column_groups = []
    current_group = {'columns': [], 'method': None, 'start_idx': 0}

    for col_idx, mapped_col in enumerate(df.columns):
        orig_col = original_columns[col_idx]
        is_log_likelihood = any(name.lower() in orig_col.lower() or name.lower() == orig_col.lower()
                                for name in LOG_LIKELIHOOD_COLUMNS)
        method = 'Accuracy' if is_log_likelihood else 'ROUGE-L F1'

        if current_group['method'] is None:
            current_group['method'] = method
            current_group['columns'].append(mapped_col)
            current_group['start_idx'] = col_idx
        elif current_group['method'] == method:
            current_group['columns'].append(mapped_col)
        else:
            column_groups.append(current_group)
            current_group = {'columns': [mapped_col], 'method': method, 'start_idx': col_idx}

    if current_group['columns']:
        column_groups.append(current_group)

    # Create figure
    n_rows, n_cols = df.shape
    fig_width = max(12, n_cols * 0.4)
    fig_height = max(8, n_rows * 0.4 + 2)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    # Create color matrix
    color_matrix = np.zeros((n_rows, n_cols, 3))

    for j, mapped_col in enumerate(df.columns):
        values = df[mapped_col].values
        base_value = values[base_model_idx]
        min_val = np.nanmin(values)
        max_val = np.nanmax(values)

        # Determine color type using original column name
        orig_col = original_columns[j]
        is_log_likelihood = any(name.lower() in orig_col.lower() or name.lower() == orig_col.lower()
                                for name in LOG_LIKELIHOOD_COLUMNS)
        color_type = 'log_likelihood' if is_log_likelihood else 'rouge'

        for i in range(n_rows):
            color_matrix[i, j] = get_color_for_value(
                values[i], base_value, min_val, max_val, color_type
            )

    # Add text annotations and highlight diagonal offset by one (i == j + 1)
    for i in range(n_rows):
        for j in range(n_cols):
            value = df.iloc[i, j]
            if pd.isna(value):
                continue

            match = (i == j + 1)  # offset by 1 downward
            fontweight = 'bold' if match else 'normal'
            ax.text(j, i, f'{value:.2f}',
                    ha="center", va="center", color="black", fontsize=8,
                    fontweight=fontweight)

            if match:
                rect = mpatches.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                          fill=False, linewidth=2.0, edgecolor='black', zorder=20)
                ax.add_patch(rect)

    # Display the matrix
    ax.imshow(color_matrix, aspect='auto')

    # Add text annotations
    for i in range(n_rows):
        for j in range(n_cols):
            value = df.iloc[i, j]
            if not pd.isna(value):
                ax.text(j, i, f'{value:.2f}',
                        ha="center", va="center", color="black", fontsize=8)

    # Set ticks and labels
    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels(df.columns, rotation=90, ha='center', fontsize=9)
    ax.set_yticklabels(df.index, fontsize=9)

    # Add column group headers
    current_pos = 0
    for group in column_groups:
        n_group_cols = len(group['columns'])
        center_pos = current_pos + (n_group_cols - 1) / 2

        ax.plot([current_pos - 0.5, current_pos + n_group_cols - 0.5],
                [-0.8, -0.8], 'k-', linewidth=2, clip_on=False)
        ax.text(center_pos, -1.2, group['method'],
                ha='center', va='bottom', fontsize=10, weight='bold')

        current_pos += n_group_cols

    # Add prominent vertical separators between different evaluation methods
    for i in range(len(column_groups) - 1):
        separator_pos = sum(len(g['columns']) for g in column_groups[:i + 1]) - 0.5
        ax.axvline(x=separator_pos, color='black', linewidth=3, linestyle='-',
                   ymin=0.0, ymax=0.99, zorder=10)

    # Add "Dataset" label above columns and "Model" label on the left
    ax.text(n_cols / 2 - 0.5, -3.5, 'Dataset', ha='center', va='top',
            fontsize=12, weight='bold')
    ax.text(-5, n_rows / 2 - 0.5, 'Model', ha='right', va='center',
            fontsize=12, weight='bold', rotation=90)

    # Create merged legend at the top
    log_legend_elements = [
        mpatches.Patch(facecolor='#57bb8a', label='Highest'),
        mpatches.Patch(facecolor='white', edgecolor='black', label='Base Model'),
        mpatches.Patch(facecolor='#e67c73', label='Lowest')
    ]

    rouge_legend_elements = [
        mpatches.Patch(facecolor='#3c78d8', label='Highest'),
        mpatches.Patch(facecolor='white', edgecolor='black', label='Base Model'),
        mpatches.Patch(facecolor='#c27ba0', label='Lowest')
    ]

    combined_handles = (
        [mpatches.Patch(facecolor='none', edgecolor='none', label='Accuracy:')] +
        log_legend_elements +
        [mpatches.Patch(facecolor='none', edgecolor='none', label='ROUGE-L F1:')] +
        rouge_legend_elements
    )

    legend = ax.legend(handles=combined_handles,
                       loc='upper center',
                       bbox_to_anchor=(0.5, 1.025),
                       ncol=8,
                       fontsize=9,
                       frameon=False,
                       columnspacing=1.0)

    for i, text in enumerate(legend.get_texts()):
        if text.get_text() in ['Accuracy:', 'ROUGE-L F1:']:
            text.set_weight('bold')

    for spine in ax.spines.values():
        spine.set_visible(False)

    x_ticks = np.arange(n_cols + 1) - 0.5
    y_ticks = np.arange(n_rows + 1) - 0.5

    for y in y_ticks:
        ax.plot([x_ticks[0], x_ticks[-1]], [y, y], color="gray", linestyle='-', linewidth=0.5)

    for x in x_ticks:
        ax.plot([x, x], [y_ticks[0], y_ticks[-1]], color="gray", linestyle='-', linewidth=0.5)

    ax.tick_params(which="minor", size=0)

    plt.tight_layout()

    # Save outputs
    output_path = Path(csv_path).parent
    plt.savefig(output_path / f'{output_prefix}_colored.png', dpi=300, bbox_inches='tight')
    plt.savefig(output_path / f'{output_prefix}_colored.pdf', bbox_inches='tight')
    print(f"Saved figures to {output_path}")

    plt.show()


if __name__ == "__main__":
    csv_path = Path(__file__).parent / "data.csv"
    create_heatmap(csv_path)
