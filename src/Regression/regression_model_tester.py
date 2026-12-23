import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import matplotlib.pyplot as plt
from ray import tune
from torch.utils.data import DataLoader, random_split

# We import train_regressor to ensure we can restore the tuner properly if needed,
# though we primarily want the results.
from src.Regression.regression_tuning import train_regressor, load_data, calculate_metrics, CONSTANTS as TUNING_CONSTANTS, get_transforms
from src.Regression.regression_model_builder import ConvRegressor
from src.Datasets.spqr_regression_dataset import SpqrRegressionSet
from src.local_paths import RAY_STORAGE_PATH

STORAGE_PATH = RAY_STORAGE_PATH
EXPERIMENT_NAME = "spqr_regression_run_03"
EMERGENCY_CHECKPOINT_NAME = "retrained_best_model.pt"

def load_best_model_from_results():
    experiment_path = os.path.join(STORAGE_PATH, EXPERIMENT_NAME)
    print(f"Loading results from: {experiment_path}")

    # 1. Restore Tuner to access results
    # We pass train_regressor as the trainable to ensure compatibility
    tuner = tune.Tuner.restore(
        experiment_path,
        trainable=train_regressor,
        resume_unfinished=False,
        restart_errored=False
    )

    # 2. Get ResultGrid
    result_grid = tuner.get_results()

    # 3. Print Experiment Statistics
    print("\n" + "="*50)
    print("EXPERIMENT STATISTICS")
    print("="*50)

    num_total = len(result_grid)
    print(f"Total Number of Experiments: {num_total}")

    # Check for failures
    errors = [r.error for r in result_grid if r.error]
    if errors:
        print(f"WARNING: {len(errors)} experiments failed!")
        for i, err in enumerate(errors):
            print(f"  Error {i+1}: {err}")
    else:
        print("All experiments finished successfully (no errors reported).")

    # 4. Get Best Result
    # We maximize R2 score as defined in our tuning script
    best_result = result_grid.get_best_result(metric="r2_score", mode="max")

    print("\n" + "="*50)
    print("BEST RESULT DETAILS")
    print("="*50)
    print(f"Best Trial ID: {best_result.metrics.get('trial_id', 'N/A')}")
    print(f"Best R2 Score:   {best_result.metrics.get('r2_score'):.4f}")
    print(f"Pixel Error:     {best_result.metrics.get('pixel_error'):.2f} px")
    print(f"Validation Loss: {best_result.metrics.get('loss'):.4f}")
    print("\nBest Configuration:")
    for k, v in best_result.config.items():
        print(f"  {k}: {v}")

    # 5. Load or Build Model
    print("\n" + "="*50)
    print("LOADING MODEL")
    print("="*50)

    model = ConvRegressor(best_result.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_loaded = False

    # Priority 1: Check for Standard Ray Tune Checkpoint
    if best_result.checkpoint:
        print(f"Ray Checkpoint found at: {best_result.checkpoint.path}")
        try:
            with best_result.checkpoint.as_directory() as checkpoint_dir:
                checkpoint_path = os.path.join(checkpoint_dir, "checkpoint.pt")
                # We expect a tuple (model_state, optimizer_state) based on our saving logic
                checkpoint_data = torch.load(checkpoint_path, map_location=device)

                # Handle both full tuple or just state dict cases for robustness
                if isinstance(checkpoint_data, tuple) or isinstance(checkpoint_data, list):
                    model_state = checkpoint_data[0]
                else:
                    model_state = checkpoint_data

                model.load_state_dict(model_state)
                print("Successfully loaded model weights from Ray checkpoint.")
                checkpoint_loaded = True
        except Exception as e:
            print(f"Failed to load Ray checkpoint: {e}")

    # Priority 2: Check for Emergency/Retrained Checkpoint
    if not checkpoint_loaded:
        emergency_path = os.path.join(experiment_path, EMERGENCY_CHECKPOINT_NAME)
        if os.path.exists(emergency_path):
            print(f"Emergency Checkpoint found at: {emergency_path}")
            try:
                # We save only state dict in quick_retrain
                model_state = torch.load(emergency_path, map_location=device)
                model.load_state_dict(model_state)
                print("Successfully loaded model weights from emergency checkpoint.")
                checkpoint_loaded = True
            except Exception as e:
                 print(f"Failed to load emergency checkpoint: {e}")

    if not checkpoint_loaded:
        print("No checkpoint found (neither Ray nor Emergency).")
        print("Building model from scratch using best configuration...")
        pass

    model.to(device)
    return model, best_result.config, checkpoint_loaded

def quick_retrain_model(model, config):
    """
    Retrains the model silently using the best configuration.
    This restores the model to the state it was in (approximately) during tuning.
    Saves the result to EMERGENCY_CHECKPOINT_NAME.
    """
    print("\n" + "="*50)
    print("QUICK RETRAINING (Silent Mode)")
    print("="*50)
    print("Re-training model to restore weights (since no checkpoint was found)...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.train()

    # 1. Setup Data (Training Set Only)
    trainloader, _ = load_data(config)

    # 2. Setup Optimizer & Criterion
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"]
    )
    criterion = nn.MSELoss()

    # 3. Training Loop
    epochs = config["max_num_epochs"]
    print(f"Training for {epochs} epochs...")

    for epoch in range(epochs):
        running_loss = 0.0
        for images, class_indices, targets in trainloader:
            images = images.to(device)
            optimizer.zero_grad()
            outputs = model(images)

            # --- Custom Loss: MSE to Closest Target ---
            loss = 0.0
            for i in range(len(outputs)):
                pred = outputs[i]
                true_centers = targets[i].to(device)

                # Find closest target (no_grad for selection)
                with torch.no_grad():
                    dists = torch.sum((true_centers - pred)**2, dim=1)
                    min_idx = torch.argmin(dists)

                closest_target = true_centers[min_idx]

                # Compute loss
                loss += criterion(pred, closest_target)

            loss = loss / len(outputs) # Mean over batch
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Minimal logging to show progress
        if (epoch + 1) % 5 == 0 or epoch == 0:
            avg_loss = running_loss / len(trainloader)
            print(f"  Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f}")

    print("Retraining complete.")

    # 4. Save Emergency Checkpoint
    experiment_path = os.path.join(STORAGE_PATH, EXPERIMENT_NAME)
    save_path = os.path.join(experiment_path, EMERGENCY_CHECKPOINT_NAME)
    try:
        torch.save(model.state_dict(), save_path)
        print(f"Saved emergency checkpoint to: {save_path}")
    except Exception as e:
        print(f"Failed to save emergency checkpoint: {e}")

    model.eval()

def test_best_model(model, config):
    """
    Evaluates the model on the TEST set (not validation).
    Reconstructs the test loader using the random seed from the config.
    """
    print("\n" + "="*50)
    print("TESTING BEST MODEL")
    print("="*50)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval()

    # 1. Recreate DataLoaders
    print(f"Loading data with seed: {config['random_seed']}...")

    # Use constants from tuning script to ensure paths/ratios are identical
    dataset = SpqrRegressionSet(
        annotations_file=TUNING_CONSTANTS["annotations_path"],
        img_dir=TUNING_CONSTANTS["img_dir"],
        transform=get_transforms(config),
        scale=config["scale"],
        simplify=TUNING_CONSTANTS["simplify"]
    )

    generator = torch.Generator().manual_seed(config["random_seed"])
    total_size = len(dataset)
    test_size = int(total_size * TUNING_CONSTANTS["test_ratio"])
    val_size = int(total_size * TUNING_CONSTANTS["validation_ratio"])
    train_size = total_size - test_size - val_size

    _, _, test_subset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=generator
    )

    testloader = DataLoader(
        test_subset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=2,
        collate_fn=dataset.get_collate_fn()
    )

    print(f"Test set size: {len(test_subset)} samples")

    # 2. Inference Loop
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, class_indices, targets in testloader:
            images = images.to(device)
            outputs = model(images)

            all_preds.extend(outputs)
            all_targets.extend(targets)

    # 3. Calculate Metrics
    # We use the helper from regression_tuning to ensure consistency
    r2, pixel_error = calculate_metrics(all_preds, all_targets)

    print("\nTest Set Results:")
    print(f"  R2 Score:    {r2:.4f}")
    print(f"  Pixel Error: {pixel_error:.2f} px")

    return r2, pixel_error

def visualize_predictions(model, config):
    """
    Visualizes predictions on random samples from the TEST set.
    Picks 5 random images per class, showing Ground Truth vs Prediction.
    Saves plots to 'results_{EXPERIMENT_NAME}' directory.
    """
    print("\n" + "="*50)
    print("VISUALIZING PREDICTIONS (Saving to Disk)")
    print("="*50)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 0. Setup Output Directory
    output_dir = os.path.join(os.getcwd(), f"results_{EXPERIMENT_NAME}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving visualization results to: {output_dir}")

    # 1. Reconstruct Dataset and Test Split (Same as test_best_model)
    dataset = SpqrRegressionSet(
        annotations_file=TUNING_CONSTANTS["annotations_path"],
        img_dir=TUNING_CONSTANTS["img_dir"],
        transform=get_transforms(config),
        scale=config["scale"],
        simplify=TUNING_CONSTANTS["simplify"]
    )

    generator = torch.Generator().manual_seed(config["random_seed"])
    total_size = len(dataset)
    test_size = int(total_size * TUNING_CONSTANTS["test_ratio"])
    val_size = int(total_size * TUNING_CONSTANTS["validation_ratio"])
    train_size = total_size - test_size - val_size

    # We only care about the test_subset here
    _, _, test_subset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=generator
    )

    # 2. Group Test Indices by Class
    # test_subset.indices gives us the indices in the original dataset
    class_indices = {}

    for original_idx in test_subset.indices:
        # We access the raw sample metadata without loading the image
        sample_meta = dataset.samples[original_idx]
        c_idx = sample_meta['class_idx']

        if c_idx not in class_indices:
            class_indices[c_idx] = []
        class_indices[c_idx].append(original_idx)

    # 3. Un-normalization tensors for display
    mean=torch.tensor([0.46704909205436707, 0.6007168292999268, 0.415838360786438]).view(3,1,1)
    std=torch.tensor([0.18046113848686218, 0.14500631392002106, 0.19885562360286713]).view(3,1,1)
    #These were used for the first runs so we need to switch them back if we want to test the runs made before the change!
    #mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    #std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    # 4. Iterate Classes and Visualize
    sorted_classes = sorted(class_indices.keys())

    model.eval()

    for c_idx in sorted_classes:
        class_name = dataset.idx_to_class[c_idx]
        indices = class_indices[c_idx]

        # Pick 5 random unique indices (or fewer if not enough samples)
        num_samples = min(5, len(indices))
        selected_indices = random.sample(indices, num_samples)

        print(f"Processing Class '{class_name}': {num_samples} samples")

        for i, idx in enumerate(selected_indices, 1):
            # Load sample
            image, _, targets = dataset[idx] # image is Tensor (C, H, W)
            filename = dataset.samples[idx]['filename']

            # Inference
            input_tensor = image.unsqueeze(0).to(device)
            with torch.no_grad():
                output = model(input_tensor).cpu().squeeze(0) # (x, y)

            pred_x, pred_y = output[0].item(), output[1].item()

            # Undo normalization for display
            disp_img = image * std + mean
            disp_img = torch.clamp(disp_img, 0, 1)
            disp_img_np = disp_img.permute(1, 2, 0).numpy() # (H, W, C)

            # Plot
            plt.figure(figsize=(10, 8))
            plt.imshow(disp_img_np)

            # Plot Ground Truth Centers (Green Circles)
            gt_centers = targets.numpy()
            if len(gt_centers) > 0:
                plt.scatter(gt_centers[:, 0], gt_centers[:, 1],
                            c='lime', s=150, marker='o', label='Ground Truth', edgecolors='black')

            # Plot Prediction (Red X)
            plt.scatter(pred_x, pred_y,
                        c='red', s=200, marker='x', linewidths=4, label='Prediction')

            # Context Labels
            plt.title(f"Class: {class_name}", fontsize=16, fontweight='bold', pad=20)

            # Footer text with filename and experiment
            plt.figtext(0.5, 0.05, f"File: {filename} | Exp: {EXPERIMENT_NAME}",
                        ha="center", fontsize=12, bbox={"facecolor":"white", "alpha":0.8, "pad":5})

            plt.legend(loc='upper right')
            plt.axis('off') # Hide axes ticks
            plt.tight_layout(rect=[0, 0.08, 1, 0.95]) # Adjust for footer text

            # Save to file
            safe_class_name = class_name.replace(" ", "_").lower()
            save_filename = f"centers_{safe_class_name}_{i}.png"
            full_save_path = os.path.join(output_dir, save_filename)

            plt.savefig(full_save_path)
            plt.close() # Close plot to free memory

            print(f"  Saved: {save_filename}")

if __name__ == "__main__":
    try:
        # 1. Load Model & Config
        model, config, checkpoint_loaded = load_best_model_from_results()

        # 2. Main Logic
        if checkpoint_loaded:
            print("\nCheckpoint successfully loaded. Proceeding to testing...")
        else:
            print("\nWARNING: No checkpoint was loaded (training results only).")
            print("Retraining model from scratch to restore best configuration...")
            quick_retrain_model(model, config)

        # 3. Test & Visualize (regardless of how we got the weights)
        test_best_model(model, config)

        # Generate plots and save to disk
        visualize_predictions(model, config)

    except Exception as e:
        print(f"\nCritical Error during visualization: {e}")
