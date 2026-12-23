import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import numpy as np
from torch.utils.data import DataLoader, random_split, Dataset
from sklearn.metrics import r2_score

from ray import tune, train
from ray.tune.schedulers import ASHAScheduler

# Project Imports
from src.Datasets.spqr_regression_dataset import SpqrRegressionSet
from src.Regression.regression_model_builder_s import ConvClassRegressor
from src.local_paths import ANNOTATIONS_FILE, IMG_DIR, RAY_STORAGE_PATH

# --- CONSTANTS ---
CONSTANTS = {
    "annotations_path": ANNOTATIONS_FILE,
    "img_dir": IMG_DIR,

    # Data Settings
    "simplify": False,
    "test_ratio": 0.2,
    "validation_ratio": 0.2,

    # Checkpointing
    "num_checkpoints_to_keep": 0,

    # Ray Settings
    "experiment_name": "spqr_regression_s_run_06",
    "storage_path": RAY_STORAGE_PATH,
    "grace_period": 3,
    "reduction_factor": 2,
    "cpu_usage": 14,
    "gpu_usage": 1.0,
    "num_workers": 4,
    "max_failures" : 3
}

# Compute the metrics
def calculate_metrics(predictions, targets, class_indices, idx_to_class):
    """
    Computes R2 and Pixel Error (Avg + Per-Class).
    """
    preds_flat = []
    targets_flat = []
    classes_flat = []

    # Structure for per-class aggregation
    class_errors = {c_idx: [] for c_idx in idx_to_class.keys()}
    class_preds = {c_idx: [] for c_idx in idx_to_class.keys()}
    class_targets = {c_idx: [] for c_idx in idx_to_class.keys()}

    for i in range(len(predictions)):
        # Tale the prediction and link it to its class
        p = predictions[i].cpu().numpy()
        t = targets[i].cpu().numpy()
        c_idx = class_indices[i].item()

        # Take the lowest error (relative to the closest point to our prediction)
        dists = np.sum((t - p)**2, axis=1)
        closest_idx = np.argmin(dists)
        closest_target = t[closest_idx]

        # We could be more efficient about it
        pixel_error = np.sqrt(dists[closest_idx])

        # Global storage
        preds_flat.append(p)
        targets_flat.append(closest_target)
        classes_flat.append(c_idx)

        # Per-class storage
        class_errors[c_idx].append(pixel_error)
        class_preds[c_idx].append(p)
        class_targets[c_idx].append(closest_target)

    preds_flat = np.array(preds_flat)
    targets_flat = np.array(targets_flat)

    # --- Global Metrics ---
    global_r2 = r2_score(targets_flat, preds_flat)

    # Take the class pixel errors and do the mean to get the average error
    all_errors = []
    for errs in class_errors.values():
        all_errors.extend(errs)
    global_pixel_error = np.mean(all_errors)

    metrics = {
        "r2_score": global_r2,
        "pixel_error": global_pixel_error
    }

    # --- Per-Class Metrics ---
    for c_idx, class_name in idx_to_class.items():
        if len(class_errors[c_idx]) > 0:
            c_r2 = r2_score(np.array(class_targets[c_idx]), np.array(class_preds[c_idx]))
            c_pe = np.mean(class_errors[c_idx])

            # Sanitize class name for metric key
            safe_name = class_name.replace(" ", "_").lower()
            metrics[f"r2_score_{safe_name}"] = c_r2
            metrics[f"pixel_error_{safe_name}"] = c_pe
        else:
            # Handle empty class for unbalanced batch
            safe_name = class_name.replace(" ", "_").lower()
            metrics[f"r2_score_{safe_name}"] = 0.0
            metrics[f"pixel_error_{safe_name}"] = 0.0

    return metrics

# 2. Data Loading
def get_transforms(config=None):
    return transforms.Compose([
        transforms.ToTensor(),
        # See tuning.py normal regression for comparison with img net
        transforms.Normalize(
            mean=[0.46704909205436707, 0.6007168292999268, 0.415838360786438],
            std=[0.18046113848686218, 0.14500631392002106, 0.19885562360286713]
        )
    ])

class FakeRegressionDataset(Dataset):
    def __init__(self, size=64):
        self.size = size
        self.idx_to_class = {0: 'class_0', 1: 'class_1', 2: 'class_2', 3: 'class_3', 4: 'class_4'}

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        img = torch.randn(3, 224, 224)
        cls_idx = torch.randint(0, 5, (1,)).item()
        centers = torch.rand(1, 2) * 224
        return img, cls_idx, centers

def load_fake_data(config):
    dataset = FakeRegressionDataset(size=128)

    def fake_collate(batch):
        imgs = torch.stack([b[0] for b in batch])
        cls = torch.tensor([b[1] for b in batch])
        targets = [b[2] for b in batch]
        return imgs, cls, targets

    trainloader = DataLoader(dataset, batch_size=config["batch_size"], collate_fn=fake_collate)
    valloader = DataLoader(dataset, batch_size=config["batch_size"], collate_fn=fake_collate)

    return trainloader, valloader, dataset.idx_to_class

def load_data(config):
    full_dataset = SpqrRegressionSet(
        annotations_file=CONSTANTS["annotations_path"],
        img_dir=CONSTANTS["img_dir"],
        transform=get_transforms(config),
        scale=config["scale"],
        simplify=CONSTANTS["simplify"]
    )

    generator = torch.Generator().manual_seed(config["random_seed"])
    total_size = len(full_dataset)
    test_size = int(total_size * CONSTANTS["test_ratio"])
    val_size = int(total_size * CONSTANTS["validation_ratio"])
    train_size = total_size - test_size - val_size

    train_subset, val_subset, test_subset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=generator
    )

    collate_fn = full_dataset.get_collate_fn()

    trainloader = DataLoader(
        train_subset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=CONSTANTS["num_workers"],
        collate_fn=collate_fn
    )

    valloader = DataLoader(
        val_subset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=CONSTANTS["num_workers"],
        collate_fn=collate_fn
    )

    return trainloader, valloader, full_dataset.idx_to_class

# ==========================================
# 3. TRAINABLE FUNCTION (Updated for ConvClassRegressor)
# ==========================================
def train_regressor(config):
    # 1. Setup Data
    if config["smoke_test"]:
        trainloader, valloader, idx_to_class = load_fake_data(config)
    else:
        trainloader, valloader, idx_to_class = load_data(config)

    # 2. Setup Model (New Class Regressor)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Note: num_classes defaults to 5 in model init
    model = ConvClassRegressor(config, num_classes=5)
    model.to(device)

    # 3. Optimizer & Criterion
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"]
    )
    criterion = nn.MSELoss()

    # 4. Training Loop
    for epoch in range(config["max_num_epochs"]):
        model.train()

        for images, class_indices, targets in trainloader:
            images = images.to(device)
            class_indices = class_indices.to(device) # Needed on GPU for model routing

            optimizer.zero_grad()

            # Forward pass now takes class_indices
            outputs = model(images, class_indices)

            # --- Custom Loss: MSE to Closest Target ---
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

        # 5. Validation Loop
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []
        all_classes = []

        # Track per-class loss accumulators
        class_losses = {c: 0.0 for c in idx_to_class.keys()}
        class_counts = {c: 0 for c in idx_to_class.keys()}

        with torch.no_grad():
            for images, class_indices, targets in valloader:
                images = images.to(device)
                class_indices = class_indices.to(device)

                outputs = model(images, class_indices)

                batch_loss = 0.0
                for i in range(len(outputs)):
                    pred = outputs[i]
                    c_idx = class_indices[i].item()
                    true_centers = targets[i].to(device)

                    dists = torch.sum((true_centers - pred)**2, dim=1)
                    min_dist = torch.min(dists)

                    batch_loss += min_dist

                    class_losses[c_idx] += min_dist.item()
                    class_counts[c_idx] += 1

                val_loss += (batch_loss / len(outputs)).item()

                all_preds.extend(outputs)
                all_targets.extend(targets)
                all_classes.extend(class_indices.cpu())

        # 6. Compute Metrics
        avg_val_loss = val_loss / len(valloader)

        # Get dictionary of global + per-class R2/Pixel Error
        metrics = calculate_metrics(all_preds, all_targets, all_classes, idx_to_class)

        # Add basic loss
        metrics["loss"] = avg_val_loss

        # Add per-class losses
        for c_idx, class_name in idx_to_class.items():
            safe_name = class_name.replace(" ", "_").lower()
            if class_counts[c_idx] > 0:
                metrics[f"loss_{safe_name}"] = class_losses[c_idx] / class_counts[c_idx]
            else:
                metrics[f"loss_{safe_name}"] = 0.0

        # 7. Reporting & Checkpointing
        checkpoint = None
        if CONSTANTS["num_checkpoints_to_keep"] > 0:
            with tune.checkpoint_dir(epoch) as checkpoint_dir:
                path = os.path.join(checkpoint_dir, "checkpoint.pt")
                torch.save((model.state_dict(), optimizer.state_dict()), path)
                checkpoint = tune.Checkpoint.from_directory(checkpoint_dir)

        tune.report(metrics, checkpoint=checkpoint)

def get_search_space(smoke_test=False):
    return {
        # --- Model Params ---
        "c": tune.choice([32, 64]),
        "k1": tune.choice([5, 7]),
        "k3": tune.choice(["same", "lower"]),
        "k5": tune.choice(["same", "lower"]),
        "f1": tune.choice([2]),
        "f2": tune.choice([2, 4, 8]),
        "padding": tune.choice(["same", "valid"]),

        # --- Training Params ---
        "lr": tune.loguniform(1e-4, 1e-2),
        "batch_size": tune.choice([16, 32, 64]),
        "weight_decay": tune.loguniform(1e-5, 1e-3),

        # --- Data Params ---
        "scale": tune.choice([False]),
        "random_seed": tune.randint(0, 10000),

        # --- Meta ---
        "smoke_test": smoke_test,
        "max_num_epochs": 2 if smoke_test else 120,
    }

def main():
    smoke_test = False

    search_space = get_search_space(smoke_test)

    scheduler = ASHAScheduler(
        metric="r2_score",
        mode="max",
        max_t=search_space["max_num_epochs"],
        grace_period=CONSTANTS["grace_period"],
        reduction_factor=CONSTANTS["reduction_factor"]
    )

    ckpt_config = tune.CheckpointConfig(
        num_to_keep=CONSTANTS["num_checkpoints_to_keep"] if CONSTANTS["num_checkpoints_to_keep"] > 0 else None,
        checkpoint_score_attribute="r2_score",
        checkpoint_score_order="max"
    )

    failure_config=tune.FailureConfig(
                # This allows each trial to fail and restart X times.
                max_failures=CONSTANTS["max_failures"]
        )

    run_config = tune.RunConfig(
        name=CONSTANTS["experiment_name"],
        storage_path=CONSTANTS["storage_path"],
        checkpoint_config=ckpt_config,
        failure_config=failure_config
    )

    tuner = tune.Tuner(
        tune.with_resources(
            train_regressor,
            resources={"cpu": CONSTANTS["cpu_usage"], "gpu": CONSTANTS["gpu_usage"]}
        ),
        param_space=search_space,
        tune_config=tune.TuneConfig(
            scheduler=scheduler,
            num_samples=2 if smoke_test else 100,
        ),
        run_config=run_config
    )

    results = tuner.fit()

    best = results.get_best_result(metric="r2_score", mode="max")
    print("\n" + "="*50)
    print("BEST TRIAL RESULTS")
    print("="*50)
    print(f"Config: {best.config}")
    print(f"Best R2 Score: {best.metrics['r2_score']:.4f}")
    print(f"Pixel Error:   {best.metrics['pixel_error']:.2f} px")
    print(f"Validation Loss: {best.metrics['loss']:.4f}")

if __name__ == "__main__":
    main()
