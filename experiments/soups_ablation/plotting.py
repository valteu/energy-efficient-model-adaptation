import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Define colors
colors = ["#002a3e", "#ffa600", "#60387a", "#d1529d"]

# Read CSV files
vera_df = pd.read_csv(Path(__file__).parent / 'vera_soups.csv')
lora_df = pd.read_csv(Path(__file__).parent /'lora_soups.csv')

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))

# Plot VeRA data
for i, col in enumerate(vera_df.columns[1:]):  # Skip 'step' column
    ax1.plot(vera_df['step'], vera_df[col], marker='o',
             color=colors[i % len(colors)], label=col, linewidth=2, markersize=3)

ax1.set_xlabel('Train Step', fontsize=12)
ax1.set_ylabel('Average Merging Weight', fontsize=12)
ax1.set_title('VeRA-Soups', fontsize=14, fontweight='bold')
ax1.legend(loc='best', fontsize=9)
ax1.grid(True, alpha=0.3)

# Plot LoRA data
for i, col in enumerate(lora_df.columns[1:]):
    ax2.plot(lora_df['step'], lora_df[col], marker='o', 
             color=colors[i % len(colors)], label=col, linewidth=2, markersize=3)

ax2.set_xlabel('Train Step', fontsize=12)
ax2.set_ylabel('Average Merging Weight', fontsize=12)
ax2.set_title('LoRA-Soups', fontsize=14, fontweight='bold')
ax2.legend(loc='best', fontsize=9)
ax2.grid(True, alpha=0.3)

# Adjust layout and display
plt.tight_layout()
plt.savefig(Path(__file__).parent / 'soup_plots.pdf', dpi=300, bbox_inches='tight')
plt.show()

print("Plot saved as 'soup_plots.pdf'")
