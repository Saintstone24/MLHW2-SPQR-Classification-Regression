import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import matplotlib.pyplot as plt
from ray import tune
from torch.utils.data import DataLoader, random_split

# Import from SMALL tuning/builder scripts
from src.Regression.regression_tuning_s import train_regressor, load_data, calculate_metrics, CONSTANTS as TUNING_CONSTANTS, get_transforms
from src.Regression.regression_model_builder_s import ConvClassRegressor
from src.Datasets.spqr_regression_dataset import SpqrRegressionSet
from src.local_paths import RAY_STORAGE_PATH

# --- CONSTANTS ---
STORAGE_PATH = RAY_STORAGE_PATH
EXPERIMENT_NAME = "spqr_regression_s_run_06"
EMERGENCY_CHECKPOINT_NAME = "retrained_best_model.pt"

def load_best_model_from_results():
    experiment_path = os.path.join(STORAGE_PATH, EXPERIMENT_NAME)
    print(f"Loading results from: {experiment_path}")

    # 1. Restore Tuner
    tuner = tune.Tuner.restore(
        experiment_path,
        trainable=train_regressor,
        resume_unfinished=False,
        restart_errored=False
    )

    # 2. Get ResultGrid
    result_grid = tuner.get_results()

    # 3. Print Stats
    num_total = len(result_grid)
    print(f"Total Number of Experiments: {num_total}")
    errors = [r.error for r in result_grid if r.error]
    if errors:
        print(f"WARNING: {len(errors)} experiments failed!")
    else:
        print("All experiments finished successfully.")

    # 4. Get Best Result
    best_result = result_grid.get_best_result(metric="r2_score", mode="max")

    print("\n" + "="*50)
    print("BEST RESULT DETAILS")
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

    model = ConvClassRegressor(best_result.config, num_classes=5)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_loaded = False

    # Checkpoints logic (Ray -> Emergency -> None)
    if best_result.checkpoint:
        print(f"Ray Checkpoint found at: {best_result.checkpoint.path}")
        try:
            with best_result.checkpoint.as_directory() as checkpoint_dir:
                checkpoint_path = os.path.join(checkpoint_dir, "checkpoint.pt")
                checkpoint_data = torch.load(checkpoint_path, map_location=device)

                if isinstance(checkpoint_data, tuple) or isinstance(checkpoint_data, list):
                    model_state = checkpoint_data[0]
                else:
                    model_state = checkpoint_data

                model.load_state_dict(model_state)
                print("Successfully loaded model weights from Ray checkpoint.")
                checkpoint_loaded = True
        except Exception as e:
            print(f"Failed to load Ray checkpoint: {e}")

    if not checkpoint_loaded:
        emergency_path = os.path.join(experiment_path, EMERGENCY_CHECKPOINT_NAME)
        if os.path.exists(emergency_path):
            print(f"Emergency Checkpoint found at: {emergency_path}")
            try:
                model_state = torch.load(emergency_path, map_location=device)
                model.load_state_dict(model_state)
                print("Successfully loaded model weights from emergency checkpoint.")
                checkpoint_loaded = True
            except Exception as e:
                 print(f"Failed to load emergency checkpoint: {e}")

    if not checkpoint_loaded:
        print("No checkpoint found. Building model from scratch...")

    model.to(device)

    return model, best_result.config, checkpoint_loaded

def quick_retrain_model(model, config):
    """
    Retrains the ENSEMBLE model silently.
    """
    print("\n" + "="*50)
    print("QUICK RETRAINING (Silent Mode)")
    print("="*50)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.train()

    # Only need train loader
    trainloader, _, _ = load_data(config)

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"]
    )
    criterion = nn.MSELoss()

    epochs = config["max_num_epochs"]
    print(f"Training for {epochs} epochs...")

    for epoch in range(epochs):
        running_loss = 0.0
        for images, class_indices, targets in trainloader:
            images = images.to(device)
            class_indices = class_indices.to(device)

            optimizer.zero_grad()
            outputs = model(images, class_indices)

            loss = 0.0
            for i in range(len(outputs)):
                pred = outputs[i]
                true_centers = targets[i].to(device)

                with torch.no_grad():
                    dists = torch.sum((true_centers - pred)**2, dim=1)
                    min_idx = torch.argmin(dists)

                closest_target = true_centers[min_idx]
                loss += criterion(pred, closest_target)

            loss = loss / len(outputs)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            avg_loss = running_loss / len(trainloader)
            print(f"  Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f}")

    print("Retraining complete.")

    # Save Emergency Checkpoint
    experiment_path = os.path.join(STORAGE_PATH, EXPERIMENT_NAME)
    save_path = os.path.join(experiment_path, EMERGENCY_CHECKPOINT_NAME)
    try:
        torch.save(model.state_dict(), save_path)
        print(f"Saved emergency checkpoint to: {save_path}")
    except Exception as e:
        print(f"Failed to save emergency checkpoint: {e}")

    model.eval()

def test_best_model(model, config):
    print("\n" + "="*50)
    print("TESTING BEST MODEL")
    print("="*50)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval()

    # Recreate DataLoaders (get idx_to_class from load_data return)
    # We need to manually split again to get test set
    full_dataset = SpqrRegressionSet(
        annotations_file=TUNING_CONSTANTS["annotations_path"],
        img_dir=TUNING_CONSTANTS["img_dir"],
        transform=get_transforms(config),
        scale=config["scale"],
        simplify=TUNING_CONSTANTS["simplify"]
    )
    idx_to_class = full_dataset.idx_to_class

    generator = torch.Generator().manual_seed(config["random_seed"])
    total_size = len(full_dataset)
    test_size = int(total_size * TUNING_CONSTANTS["test_ratio"])
    val_size = int(total_size * TUNING_CONSTANTS["validation_ratio"])
    train_size = total_size - test_size - val_size

    _, _, test_subset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=generator
    )

    testloader = DataLoader(
        test_subset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=4,
        collate_fn=full_dataset.get_collate_fn()
    )

    print(f"Test set size: {len(test_subset)} samples")

    all_preds = []
    all_targets = []
    all_classes = []

    with torch.no_grad():
        for images, class_indices, targets in testloader:
            images = images.to(device)
            class_indices = class_indices.to(device)
            outputs = model(images, class_indices)

            all_preds.extend(outputs)
            all_targets.extend(targets)
            all_classes.extend(class_indices.cpu())

    # Use updated metrics calculator
    metrics = calculate_metrics(all_preds, all_targets, all_classes, idx_to_class)

    print("\nTest Set Results:")
    print(f"  Global R2 Score:    {metrics['r2_score']:.4f}")
    print(f"  Global Pixel Error: {metrics['pixel_error']:.2f} px")
    print("\nPer-Class Performance:")
    for key, val in metrics.items():
        if key.startswith('r2_score_'):
            cls_name = key.replace('r2_score_', '')
            pe_key = f"pixel_error_{cls_name}"
            pe_val = metrics.get(pe_key, 0.0)
            print(f"  {cls_name.title():<10} | R2: {val:.4f} | Error: {pe_val:.2f} px")

def visualize_predictions(model, config):
    print("\n" + "="*50)
    print("VISUALIZING PREDICTIONS (Saving to Disk)")
    print("="*50)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = os.path.join(os.getcwd(), f"results_{EXPERIMENT_NAME}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving visualization results to: {output_dir}")

    # 1. Setup Dataset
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

    # 2. Group Test Indices
    class_indices = {}
    for original_idx in test_subset.indices:
        sample_meta = dataset.samples[original_idx]
        c_idx = sample_meta['class_idx']
        if c_idx not in class_indices:
            class_indices[c_idx] = []
        class_indices[c_idx].append(original_idx)


    mean=torch.tensor([0.46704909205436707, 0.6007168292999268, 0.415838360786438]).view(3,1,1)
    std=torch.tensor([0.18046113848686218, 0.14500631392002106, 0.19885562360286713]).view(3,1,1)
    #These were used for the first runs so we need to switch them back if we want to test the runs made before the change!
    #mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    #std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    sorted_classes = sorted(class_indices.keys())
    model.eval()

    for c_idx in sorted_classes:
        class_name = dataset.idx_to_class[c_idx]
        indices = class_indices[c_idx]

        num_samples = min(5, len(indices))
        selected_indices = random.sample(indices, num_samples)

        print(f"Processing Class '{class_name}': {num_samples} samples")

        for i, idx in enumerate(selected_indices, 1):
            image, _, targets = dataset[idx] # image is Tensor (C, H, W)
            filename = dataset.samples[idx]['filename']

            # Inference setup
            input_tensor = image.unsqueeze(0).to(device)
            # Create dummy class index tensor for routing
            dummy_class_idx = torch.tensor([c_idx], device=device)

            with torch.no_grad():
                # PASS CLASS INDEX TO MODEL
                output = model(input_tensor, dummy_class_idx).cpu().squeeze(0) # (x, y)

            pred_x, pred_y = output[0].item(), output[1].item()

            # Display logic
            disp_img = image * std + mean
            disp_img = torch.clamp(disp_img, 0, 1)
            disp_img_np = disp_img.permute(1, 2, 0).numpy() # (H, W, C)

            plt.figure(figsize=(10, 8))
            plt.imshow(disp_img_np)

            gt_centers = targets.numpy()
            if len(gt_centers) > 0:
                plt.scatter(gt_centers[:, 0], gt_centers[:, 1],
                            c='lime', s=150, marker='o', label='Ground Truth', edgecolors='black')

            plt.scatter(pred_x, pred_y,
                        c='red', s=200, marker='x', linewidths=4, label='Prediction')

            plt.title(f"Class: {class_name} (Ensemble)", fontsize=16, fontweight='bold', pad=20)
            plt.figtext(0.5, 0.05, f"File: {filename} | Exp: {EXPERIMENT_NAME}",
                        ha="center", fontsize=12, bbox={"facecolor":"white", "alpha":0.8, "pad":5})

            plt.legend(loc='upper right')
            plt.axis('off')
            plt.tight_layout(rect=[0, 0.08, 1, 0.95])

            safe_class_name = class_name.replace(" ", "_").lower()
            save_filename = f"centers_{safe_class_name}_{i}.png"
            full_save_path = os.path.join(output_dir, save_filename)

            plt.savefig(full_save_path)
            plt.close()

            print(f"  Saved: {save_filename}")

if __name__ == "__main__":
    try:
        model, config, checkpoint_loaded = load_best_model_from_results()

        if checkpoint_loaded:
            print("\nCheckpoint successfully loaded. Proceeding to testing...")
        else:
            print("\nWARNING: No checkpoint was loaded (training results only).")
            print("Retraining ensemble model from scratch...")
            quick_retrain_model(model, config)

        test_best_model(model, config)
        visualize_predictions(model, config)

    except Exception as e:
        print(f"\nCritical Error during visualization: {e}")
