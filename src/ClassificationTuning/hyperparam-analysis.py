import os

from ray import tune
from ray.tune import ResultGrid
from ray.tune.examples.mnist_pytorch import train_mnist
from ray.tune import Result
import pandas
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import numpy as np

import src.ClassificationTuning.raytuner as rt
import src.Utils.data_utils as du

tunerun = rt.RayTuner("rayconfig.json")
run_config = du.load_config("rayconfig.json")

tunerun.load_configuration()
print("rt config loaded")

storage_path = run_config["ray"]["storage_path"]
exp_name = run_config["ray"]["experiment_name"]

experiment_path = os.path.join(storage_path, exp_name)
print(f"Loading results from {experiment_path}...")

restored_tuner = tune.Tuner.restore(experiment_path, trainable=tunerun.train_model)
result_grid = restored_tuner.get_results()

global_df = result_grid.get_dataframe(filter_metric="f1_score", filter_mode="max")

print("Shortest training time:", global_df["time_total_s"].min())
print("Longest training time:", global_df["time_total_s"].max())
print("Total training time:", global_df['time_total_s'].sum())

best_result_f1: Result = result_grid.get_best_result(metric="f1_score", mode="max")

best_df = best_result_f1.metrics_dataframe
print("Best result dataframe:")
print(best_df)
print("Available columns:")
print(best_df.columns.tolist())

idx_to_class = {0: 'ball', 1: 'robot', 2: 'goalpost', 3: 'goalspot', 4: 'centerspot'}
# Setting up a 2x3 grid to accommodate all plots including the merged one and config
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# 1. f1_score vs config/lr
sns.scatterplot(data=global_df, x='config/lr', y='f1_score', ax=axes[0, 0])
axes[0, 0].set_title('f1_score vs Learning Rate')

# 2. f1_score vs config/use_class_weighting
sns.violinplot(data=global_df, x='config/use_class_weighting', y='f1_score', ax=axes[0, 1])
axes[0, 1].set_title('f1_score vs Class Weighting')

# 3. Confusion Matrix (Top Right)
with best_result_f1.checkpoint.as_directory() as checkpoint_dir:
    confusion_matrix = np.load(os.path.join(checkpoint_dir, "confusion_matrix.npy"))
    # Normalize
    norm_matrix = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis]
    labels = [idx_to_class.get(i, i) for i in range(confusion_matrix.shape[0])]

    sns.heatmap(norm_matrix, annot=confusion_matrix, fmt='d', cmap='Blues', ax=axes[0, 2],
                xticklabels=labels, yticklabels=labels)
    axes[0, 2].set_title("Best Result Confusion Matrix")

# 4. f1_score vs config/use_data_augmentation
sns.violinplot(data=global_df, x='config/use_data_augmentation', y='f1_score', ax=axes[1, 0])
axes[1, 0].set_title('f1_score vs Data Augmentation')

# 5. Combined Weight Decay and Momentum (Scatter with Hue)
# This replaces the separate plots
sc = sns.scatterplot(data=global_df, x='config/weight_decay', y='config/momentum',
                     hue='f1_score', palette='viridis', size='f1_score', sizes=(50, 200), ax=axes[1, 1])
axes[1, 1].set_title('Weight Decay vs Momentum (Color=F1)')
axes[1, 1].legend(title='f1_score', bbox_to_anchor=(1.05, 1), loc='upper left')

# 6. Model Configuration and Selected Metrics
axes[1, 2].axis('off')

# Config section
config_items = [f"{k}: {v}" for k, v in best_result_f1.config.items()]

# Metrics section (filtered)
selected_metrics = ['loss', 'f1_score', 'accuracy']
metric_items = []
for m in selected_metrics:
    val = best_result_f1.metrics.get(m, 'N/A')
    if isinstance(val, float):
        metric_items.append(f"{m}: {val:.4f}")
    else:
        metric_items.append(f"{m}: {val}")

full_text = f"MODEL: {exp_name}\n\nCONFIG:\n" + "\n".join(config_items) + "\n\nMETRICS:\n" + "\n".join(metric_items)

axes[1, 2].text(0.05, 0.95, full_text, transform=axes[1, 2].transAxes,
                verticalalignment='top', fontsize=10, family='monospace')
axes[1, 2].set_title("Configuration & Key Metrics")

plt.tight_layout()
plt.savefig(f"hyperparameters-analysis-{exp_name}.png")
plt.show()

# Constants and Data
CLASS_COLORS = ['#61a0af', '#d64045', '#253031', '#679436', '#b88b4a']
class_columns = ['f1_class_ball', 'f1_class_robot', 'f1_class_goalpost', 'f1_class_goalspot', 'f1_class_centerspot']

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Loss over epochs
sns.lineplot(data=best_df, x=best_df.index, y='loss', ax=axes[0, 0])
axes[0, 0].set_title('Loss over epochs')
axes[0, 0].set_xlabel('Epoch')

# 2. Accuracy over epochs
sns.lineplot(data=best_df, x=best_df.index, y='accuracy', ax=axes[0, 1])
axes[0, 1].set_title('Accuracy over epochs')
axes[0, 1].set_xlabel('Epoch')

# 3. f1_score over epochs
sns.lineplot(data=best_df, x=best_df.index, y='f1_score', ax=axes[1, 0])
axes[1, 0].set_title('f1_score over epochs')
axes[1, 0].set_xlabel('Epoch')

# 4. f1 score of each class
for col, color in zip(class_columns, CLASS_COLORS):
    sns.lineplot(x=best_df.index, y=best_df[col], ax=axes[1, 1], label=col, color=color)

axes[1, 1].set_title('Class F1 Scores over epochs')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('F1 Score')
axes[1, 1].legend()

# Add the main title
fig.suptitle(f"Best model (F1) Results - {exp_name}", fontsize=16)

plt.tight_layout()
plt.subplots_adjust(top=0.92) # Adjust to make room for the suptitle
plt.savefig(f"best_model_analysis_{exp_name}.png")
plt.show()
