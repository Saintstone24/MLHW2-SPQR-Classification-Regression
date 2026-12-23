import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from ray import tune

# Import trainable to ensure compatibility when restoring
from src.Regression.regression_tuning import train_regressor
from src.Regression.regression_model_builder import ConvRegressor
from src.local_paths import RAY_STORAGE_PATH

# --- CONSTANTS ---
# Must match the constants used in regression_tuning.py / regression_visualization.py
STORAGE_PATH = RAY_STORAGE_PATH
EXPERIMENT_NAME = "spqr_regression_run_03"

def analyze_experiment():
    experiment_path = os.path.join(STORAGE_PATH, EXPERIMENT_NAME)
    print(f"Loading results from: {experiment_path}")

    # 1. Restore Tuner
    # We pass train_regressor as the trainable to ensure compatibility
    try:
        tuner = tune.Tuner.restore(
            experiment_path,
            trainable=train_regressor,
            resume_unfinished=False,
            restart_errored=False
        )
    except Exception as e:
        print(f"Failed to restore tuner from {experiment_path}. Error: {e}")
        return

    result_grid = tuner.get_results()

    # 2. Global DataFrame Construction
    # We want the max R2 score for each trial to represent that trial's performance
    global_df = result_grid.get_dataframe(filter_metric="r2_score", filter_mode="max")

    # 3. Print Statistics
    print("\n" + "="*50)
    print("EXPERIMENT STATISTICS")
    print("="*50)

    num_total = len(result_grid)
    errors = [r for r in result_grid if r.error]
    num_errors = len(errors)

    print(f"Total Experiments: {num_total}")
    if errors:
        print(f"\nWARNING: {len(errors)} experiments failed!")
        print("Details of failed experiments:")
        for i, result in enumerate(errors):
            print(f"--- Error #{i+1} ---")
            print(f"Config: {result.config}")
            print(f"Error Message: {result.error}")
            print("-" * 30)
    else:
        print("All experiments finished successfully.")

    total_time = global_df["time_total_s"].sum()
    mean_time = global_df["time_total_s"].mean()
    print(f"Total Execution Time: {total_time:.2f} s ({total_time/3600:.2f} h)")
    print(f"Mean Time per Config: {mean_time:.2f} s")

    # Set Seaborn theme
    sns.set_theme(style="whitegrid")

    # --- Setup Output Directory ---
    output_dir = os.path.join(os.getcwd(), f"results_{EXPERIMENT_NAME}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving analysis plots to: {output_dir}")

    # ==========================================
    # PLOT 1: General Experiment Analysis (2x2)
    # ==========================================
    fig1, axes1 = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Learning Rate vs R2
    # Fix: Ensure palette is used with hue
    sns.scatterplot(data=global_df, x='config/lr', y='r2_score', ax=axes1[0, 0], hue='r2_score', palette='viridis', size='r2_score', legend=False)
    axes1[0, 0].set_title('Learning Rate vs R2 Score')
    axes1[0, 0].set_xscale('log') # LR is usually log scale

    # 2. Weight Decay vs R2
    # Fix: Ensure palette is used with hue
    sns.scatterplot(data=global_df, x='config/weight_decay', y='r2_score', ax=axes1[0, 1], hue='r2_score', palette='viridis', size='r2_score', legend=False)
    axes1[0, 1].set_title('Weight Decay vs R2 Score')
    axes1[0, 1].set_xscale('log')

    # 3. Batch Size vs R2 (Violin)
    sns.violinplot(data=global_df, x='config/batch_size', y='r2_score', ax=axes1[1, 0], palette="muted", hue='config/batch_size', legend=False)
    axes1[1, 0].set_title('Batch Size vs R2 Score')

    # 4. Batch Size vs Training Time (Catplot -> Boxplot/Strip)
    # Note: catplot is figure-level, so we use boxplot/stripplot for axes-level plotting
    sns.boxplot(data=global_df, x='config/batch_size', y='time_total_s', ax=axes1[1, 1], palette="pastel", hue='config/batch_size', legend=False)
    sns.stripplot(data=global_df, x='config/batch_size', y='time_total_s', ax=axes1[1, 1], color=".3", alpha=0.6)
    axes1[1, 1].set_title('Batch Size vs Training Time')

    fig1.suptitle(f"Experiment {EXPERIMENT_NAME} Analysis", fontsize=16)
    plt.tight_layout()
    save_path1 = os.path.join(output_dir, f"analysis_{EXPERIMENT_NAME}_general.png")
    plt.savefig(save_path1)
    print(f"Saved {save_path1}")
    plt.close()


    # ==========================================
    # PLOT 2: Model Classifier Analysis (2x2)
    # ==========================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Channel Size (c) vs R2 (Catplot -> Boxplot)
    sns.boxplot(data=global_df, x='config/c', y='r2_score', ax=axes2[0, 0], palette="coolwarm", hue='config/c', legend=False)
    axes2[0, 0].set_title('Channel Size (c) vs R2 Score')

    # 2. Channel Size (c) vs Time (Catplot -> Boxplot)
    sns.boxplot(data=global_df, x='config/c', y='time_total_s', ax=axes2[0, 1], palette="coolwarm", hue='config/c', legend=False)
    axes2[0, 1].set_title('Channel Size (c) vs Training Time')

    # Create a tuple column for (f1, f2)
    global_df['f1_f2'] = global_df.apply(lambda row: f"({row['config/f1']}, {row['config/f2']})", axis=1)

    # 3. (f1, f2) vs R2
    pivot_r2 = global_df.pivot_table(index='config/f1', columns='config/f2', values='r2_score', aggfunc='mean')
    sns.heatmap(pivot_r2, annot=True, cmap="YlGnBu", ax=axes2[1, 0], fmt=".3f")
    axes2[1, 0].set_title('Mean R2 Score for (f1, f2) pairs')
    axes2[1, 0].set_xlabel('f2 Factor')
    axes2[1, 0].set_ylabel('f1 Factor')

    # 4. (f1, f2) vs Time
    pivot_time = global_df.pivot_table(index='config/f1', columns='config/f2', values='time_total_s', aggfunc='mean')
    sns.heatmap(pivot_time, annot=True, cmap="Oranges", ax=axes2[1, 1], fmt=".1f")
    axes2[1, 1].set_title('Mean Training Time for (f1, f2) pairs')
    axes2[1, 1].set_xlabel('f2 Factor')
    axes2[1, 1].set_ylabel('f1 Factor')

    fig2.suptitle(f"Experiment {EXPERIMENT_NAME} Model Classifier Analysis", fontsize=16)
    plt.tight_layout()
    save_path2 = os.path.join(output_dir, f"analysis_{EXPERIMENT_NAME}_classifier.png")
    plt.savefig(save_path2)
    print(f"Saved {save_path2}")
    plt.close()


    # ==========================================
    # PLOT 3: Model Features Analysis (2x3)
    # ==========================================

    # --- Helper Logic to Disambiguate Kernels ---
    def resolve_kernels(row):
        # Resolve k3
        k1 = row['config/k1']
        if row['config/k3'] == 'same':
            k3_val = k1
        else:
            k3_val = k1 - 2

        # Resolve k5
        if row['config/k5'] == 'same':
            k5_val = k3_val
        else:
            k5_val = k3_val - 2

        return pd.Series([k3_val, k5_val])

    global_df[['resolved_k3', 'resolved_k5']] = global_df.apply(resolve_kernels, axis=1)

    # ---------------------------------------------

    fig3, axes3 = plt.subplots(2, 3, figsize=(18, 12))

    # 1. K1 vs R2 (Violin) - Simple distribution
    sns.violinplot(data=global_df, x='config/k1', y='r2_score', ax=axes3[0, 0], palette="Set2", hue='config/k1', legend=False)
    axes3[0, 0].set_title('k1 vs R2 Score')

    # 2. K3 vs R2 (Violin Split)
    # "same" vs "lower" on X axis.
    # Split the violin by 'config/k1' (5 or 7).
    # This shows: Left side of 'same' is k1=5 (so k3=5). Right side of 'same' is k1=7 (so k3=7).
    sns.violinplot(data=global_df, x='config/k3', y='r2_score', hue='config/k1', split=True, ax=axes3[0, 1], palette="Set2")
    axes3[0, 1].set_title('k3 vs R2 Score (Split by k1)')

    # 3. K5 Heatmap
    # X-axis: Resolved k3 value (3, 5, 7)
    # Y-axis: Resolved k5 value (1, 3, 5, 7)
    # Color: Mean R2 Score
    pivot_k5 = global_df.pivot_table(index='resolved_k5', columns='resolved_k3', values='r2_score', aggfunc='mean')
    # Sort index descending so high numbers are top-left usually, or keeping natural order
    pivot_k5 = pivot_k5.sort_index(ascending=False)
    sns.heatmap(pivot_k5, annot=True, cmap="YlGnBu", ax=axes3[0, 2], fmt=".3f")
    axes3[0, 2].set_title('Mean R2: k3 val (X) vs k5 val (Y)')
    axes3[0, 2].set_xlabel('Resolved k3 Value')
    axes3[0, 2].set_ylabel('Resolved k5 Value')

    # Bottom Row: Training Time Analysis

    # 4. K1 vs Time (Boxplot)
    sns.boxplot(data=global_df, x='config/k1', y='time_total_s', ax=axes3[1, 0], palette="Set3", hue='config/k1', legend=False)
    axes3[1, 0].set_title('k1 vs Training Time')

    # 5. Resolved K3 vs Time (Boxplot) - Explicit values (3, 5, 7)
    sns.boxplot(data=global_df, x='resolved_k3', y='time_total_s', ax=axes3[1, 1], palette="Set3", hue='resolved_k3', legend=False)
    axes3[1, 1].set_title('Resolved k3 vs Training Time')

    # 6. Resolved K5 vs Time (Boxplot) - Explicit values (1, 3, 5, 7)
    sns.boxplot(data=global_df, x='resolved_k5', y='time_total_s', ax=axes3[1, 2], palette="Set3", hue='resolved_k5', legend=False)
    axes3[1, 2].set_title('Resolved k5 vs Training Time')

    fig3.suptitle(f"Experiment {EXPERIMENT_NAME} Model Features Analysis", fontsize=16)
    plt.tight_layout()
    save_path3 = os.path.join(output_dir, f"analysis_{EXPERIMENT_NAME}_features.png")
    plt.savefig(save_path3)
    print(f"Saved {save_path3}")
    plt.close()


    # ==========================================
    # PLOT 4: Best Model Analysis (2x2)
    # ==========================================
    # Get best result
    best_result = result_grid.get_best_result(metric="r2_score", mode="max")
    best_df = best_result.metrics_dataframe

    fig4, axes4 = plt.subplots(2, 2, figsize=(14, 10))

    # 1. R2 over epochs
    sns.lineplot(data=best_df, x=best_df.index, y='r2_score', ax=axes4[0, 0], marker='o')
    axes4[0, 0].set_title('Best Model: R2 Score over Epochs')
    axes4[0, 0].set_xlabel('Epoch')
    axes4[0, 0].set_ylabel('R2 Score')
    axes4[0, 0].grid(True)

    # 2. MSE (Loss) over epochs
    # Note: 'loss' in metrics dataframe corresponds to the validation loss
    sns.lineplot(data=best_df, x=best_df.index, y='loss', ax=axes4[0, 1], marker='o', color='orange')
    axes4[0, 1].set_title('Best Model: Val Loss (MSE) over Epochs')
    axes4[0, 1].set_xlabel('Epoch')
    axes4[0, 1].set_ylabel('MSE Loss')
    axes4[0, 1].grid(True)

    # 3. Pixel Error over epochs
    sns.lineplot(data=best_df, x=best_df.index, y='pixel_error', ax=axes4[1, 0], marker='o', color='green')
    axes4[1, 0].set_title('Best Model: Pixel Error over Epochs')
    axes4[1, 0].set_xlabel('Epoch')
    axes4[1, 0].set_ylabel('Error (px)')
    axes4[1, 0].grid(True)

    # 4. Model Config Text
    axes4[1, 1].axis('off')

    # Extract only model structure params
    cfg = best_result.config

    # --- Instantiate model to get parameter count ---
    temp_model = ConvRegressor(cfg)
    total_params = temp_model.summarize()
    # ------------------------------------------------

    model_config_text = "BEST MODEL CONFIGURATION\n" + "-"*30 + "\n"
    model_keys = ['c', 'k1', 'k3', 'k5', 'f1', 'f2']

    # Calculate hidden layer units for display
    c = cfg['c']
    f1 = cfg['f1']
    f2 = cfg['f2']
    input_units = c * 16
    u1 = int(input_units / f1)
    u2 = int(u1 / f2)

    model_config_text += f"Channels (c): {c}\n"
    model_config_text += f"Kernel 1 (k1): {cfg['k1']}\n"
    model_config_text += f"Kernel 3 (k3): {cfg['k3']}\n"
    model_config_text += f"Kernel 5 (k5): {cfg['k5']}\n"
    model_config_text += f"FC Reduction 1 (f1): {f1}\n"
    model_config_text += f"FC Reduction 2 (f2): {f2}\n\n"
    model_config_text += "Architecture Detail:\n"
    model_config_text += f"  Conv Out: {input_units} units\n"
    model_config_text += f"  FC1 Out:  {u1} units\n"
    model_config_text += f"  FC2 Out:  {u2} units\n"
    model_config_text += f"  Trainable Params: {total_params:,}\n"

    axes4[1, 1].text(0.1, 0.5, model_config_text, fontsize=12, family='monospace', va='center')
    axes4[1, 1].set_title('Model Configuration')

    fig4.suptitle(f"Experiment {EXPERIMENT_NAME} Best Model", fontsize=16)
    plt.tight_layout()
    save_path4 = os.path.join(output_dir, f"analysis_{EXPERIMENT_NAME}_best_model.png")
    plt.savefig(save_path4)
    print(f"Saved {save_path4}")

    if "config/padding" in best_df:
        fig5, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 1. Padding vs R2 Score
        sns.violinplot(data=best_df, x='config/padding', y='r2_score', ax=axes[0], palette="muted", hue='config/padding', legend=False)
        # Add strip plot to see individual points
        sns.stripplot(data=best_df, x='config/padding', y='r2_score', ax=axes[0], color=".3", alpha=0.6)
        axes[0].set_title('Padding Type vs R2 Score')
        axes[0].set_xlabel('Padding Type')
        axes[0].set_ylabel('R2 Score')

        # 2. Padding vs Training Time
        sns.boxplot(data=best_df, x='config/padding', y='time_total_s', ax=axes[1], palette="pastel", hue='config/padding', legend=False)
        sns.stripplot(data=best_df, x='config/padding', y='time_total_s', ax=axes[1], color=".3", alpha=0.6)
        axes[1].set_title('Padding Type vs Training Time')
        axes[1].set_xlabel('Padding Type')
        axes[1].set_ylabel('Total Training Time (s)')

        fig5.suptitle(f"Padding Analysis: {EXPERIMENT_NAME}", fontsize=16)
        plt.tight_layout()

        save_path = os.path.join(output_dir, f"analysis_{EXPERIMENT_NAME}_padding.png")
        plt.savefig(save_path)
        print(f"Saved plot to: {save_path}")
    else:
        print("Skipping padding: experiment had not registered it.")

    plt.close()

    print("\nAnalysis Complete.")

if __name__ == "__main__":
    analyze_experiment()
