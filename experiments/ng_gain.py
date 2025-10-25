import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration
csv_dir = Path("experiments/csvs/result")
task_types = ["qa", "nlu", "nlg"]

# Function to extract number of perfect adapters from subscenario


def extract_num_adapters(subscenario):
    """Extract number from subscenario like 'qa_0', 'nlu_2', etc."""
    if pd.isna(subscenario):
        return None
    parts = str(subscenario).split('_')
    if len(parts) >= 2:
        try:
            return int(parts[-1])
        except ValueError:
            return None
    return None

# Function to process data for each task type


def process_task_data(task_type):
    """Process CSV data for a given task type."""
    csv_path = csv_dir / f"result_{task_type}.csv"

    # Read CSV
    df_all = pd.read_csv(csv_path)

    # Extract number of perfect adapters
    df = df_all
    df['num_perfect_adapters'] = df_all['subscenario'].apply(extract_num_adapters)

    # Filter out rows without num_perfect_adapters
    df = df[df['num_perfect_adapters'].notna()].copy()

    # Get Task FFT baseline performance
    task_fft = df_all[df_all['model'] == f'{task_type}_ff_v1']
    print(f"{task_type}_ff_v1 performance data:\n", task_fft)
    if len(task_fft) > 0:
        task_fft_performance = task_fft['summary'].values[0]
    else:
        task_fft_performance = None
        print(f"Warning: No Task FFT found for {task_type}")

    # Get vera_soups data as baseline
    vera_soups_data = df[df['model'] == 'vera_soups'].copy()
    if len(vera_soups_data) == 0:
        print(f"Warning: No vera_soups data found for {task_type}")
        return df, task_fft_performance, [], None

    # Identify all non-ng models (excluding special models)
    models = df['model'].unique()
    comparison_models = []

    for model in models:
        if model.endswith("_ng"):
        # if not model.endswith('_ng') and "soups" in model: #  not in ['vera_soups', f'{task_type}_ff_v1']:
            comparison_models.append(model)

    return df, task_fft_performance, comparison_models, vera_soups_data

# Function to calculate gains compared to vera_soups


def calculate_gains_vs_vera_soups(df, comparison_model, vera_soups_data, task_fft_performance):
    """Calculate average performance gain from comparison_model to vera_soups."""

    # Get data for comparison model
    model_data = df[df['model'] == comparison_model].copy()

    # Merge on num_perfect_adapters
    merged = model_data.merge(
        vera_soups_data,
        on='num_perfect_adapters',
        suffixes=('_model', '_vera')
    )

    if len(merged) == 0:
        return None

    # Calculate gains (model performance - vera_soups performance) normalized by task_fft
    merged['gain'] = merged['summary_model']  # (  merged['summary_model'] - merged['summary_vera']) / merged['summary_vera']

    # Group by num_perfect_adapters and calculate mean gain
    gains_by_adapters = merged.groupby('num_perfect_adapters')['gain'].mean().reset_index()

    return gains_by_adapters

# Main plotting function


def plot_task_type(task_type):
    """Create line plot for a specific task type."""
    df, task_fft_performance, comparison_models, vera_soups_data = process_task_data(task_type)

    if vera_soups_data is None or len(vera_soups_data) == 0:
        print(f"No vera_soups data found for {task_type}")
        return

    if len(comparison_models) == 0:
        print(f"No comparison models found for {task_type}")
        return

    plt.figure(figsize=(10, 6))

    # Plot gains for each comparison model
    for model in comparison_models:
        # if "soups" in model:
            # continue
        gains = calculate_gains_vs_vera_soups(df, model, vera_soups_data, task_fft_performance)
        if gains is not None and len(gains) > 0:
            plt.plot(
                gains['num_perfect_adapters'],
                gains['gain'],
                marker='o',
                label=model,
                linewidth=2,
                markersize=8
            )

    # Formatting
    plt.xlabel('Number of Perfect Adapters', fontsize=12)
    plt.ylabel('Performance Gain vs vera_soups (normalized by FFT)', fontsize=12)
    plt.title(f'Performance Comparison to vera_soups ({task_type.upper()})', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5, label='vera_soups baseline')

    # Set integer ticks for x-axis
    if len(df['num_perfect_adapters'].unique()) > 0:
        x_ticks = sorted(df['num_perfect_adapters'].unique())
        plt.xticks(x_ticks)

    plt.tight_layout()

    # Save plot
    output_path = f'performance_gain_{task_type}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {output_path}")

    plt.show()


# Generate plots for all task types
if __name__ == "__main__":
    for task_type in task_types:
        print(f"\nProcessing {task_type}...")
        try:
            plot_task_type(task_type)
        except Exception as e:
            print(f"Error processing {task_type}: {e}")
            import traceback
            traceback.print_exc()
