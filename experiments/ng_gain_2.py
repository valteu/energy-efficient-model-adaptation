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
    df = pd.read_csv(csv_path)

    # Extract number of perfect adapters
    df['num_perfect_adapters'] = df['subscenario'].apply(extract_num_adapters)

    # Filter out rows without num_perfect_adapters
    df = df[df['num_perfect_adapters'].notna()].copy()

    # Get Task FFT baseline performance
    task_fft = df[df['model'] == 'Task FFT']
    if len(task_fft) > 0:
        task_fft_performance = task_fft['summary'].values[0]
    else:
        task_fft_performance = None
        print(f"Warning: No Task FFT found for {task_type}")

    # Identify models with both regular and _ng versions
    models = df['model'].unique()
    base_models = set()
    ng_models = set()

    for model in models:
        if not any([a for a in ["ties", "lego", "dare"] if a in model]):
            continue
        if model.endswith('_ng'):
            ng_models.add(model)
            base_models.add(model[:-3])  # Remove '_ng' suffix
        elif model not in ['Task FFT', 'Task LoRA', 'basemodel']:
            base_models.add(model)

    # Find models that have both versions
    paired_models = []
    for base in base_models:
        ng_version = base + '_ng'
        if ng_version in ng_models:
            paired_models.append(base)

    return df, task_fft_performance, paired_models

# Function to calculate average gains


def calculate_gains(df, base_model, task_fft_performance):
    """Calculate average performance gain from base to _ng version."""
    ng_model = base_model + '_ng'

    # Get data for both versions
    base_data = df[df['model'] == base_model].copy()
    ng_data = df[df['model'] == ng_model].copy()

    # Merge on num_perfect_adapters
    merged = base_data.merge(
        ng_data,
        on='num_perfect_adapters',
        suffixes=('_base', '_ng')
    )

    if len(merged) == 0:
        return None

    # Calculate gains (ng performance - base performance)
    merged['gain'] = (merged['summary_ng'] - merged['summary_base']) / merged['summary_base']

    # Group by num_perfect_adapters and calculate mean gain
    gains_by_adapters = merged.groupby('num_perfect_adapters')['gain'].mean().reset_index()

    return gains_by_adapters

# Main plotting function


def plot_task_type(task_type):
    """Create line plot for a specific task type."""
    df, task_fft_performance, paired_models = process_task_data(task_type)

    if len(paired_models) == 0:
        print(f"No paired models found for {task_type}")
        return

    plt.figure(figsize=(10, 6))

    # Plot gains for each paired model
    for model in paired_models:
        gains = calculate_gains(df, model, task_fft_performance)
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
    plt.ylabel('Average Performance Gain (NG - Base)', fontsize=12)
    plt.title(f'Performance Gain: Base vs NG Versions ({task_type.upper()})', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)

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
