import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import numpy as np
from torch.utils.data import DataLoader, random_split, Dataset
from sklearn.metrics import r2_score

from ray import tune
from ray.tune.schedulers import ASHAScheduler

# Project Imports
from src.Datasets.spqr_regression_dataset import SpqrRegressionSet
from src.Regression.regression_model_builder import ConvRegressor
from src.local_paths import ANNOTATIONS_FILE, IMG_DIR, RAY_STORAGE_PATH

# --- CONSTANTS ---
CONSTANTS = {
    # Data Paths
    "annotations_path": ANNOTATIONS_FILE,
    "img_dir": IMG_DIR,
    # Data Settings
    "simplify": False,
    "test_ratio": 0.2,
    "validation_ratio": 0.2,

    # Checkpointing (0 = disabled, >0 = keep top N)
    "num_checkpoints_to_keep": 0,

    # Ray Settings
    "experiment_name": "spqr_regression_run_04",
    "storage_path": RAY_STORAGE_PATH,
    "grace_period": 1,
    "reduction_factor": 2,
    "cpu_usage": 7,
    "gpu_usage": 0.5,
    "num_workers": 2
}


def calculate_metrics(predictions, targets):
    """
    Computes R2 and Mean Euclidean Distance (Pixel Error).
    """
    preds_flat = []
    targets_flat = []
    distances = []

    for pred, true_centers in zip(predictions, targets):
        p = pred.cpu().numpy()
        t = true_centers.cpu().numpy()

        # Take the lowest error (relative to the closest point to our prediction)
        dists = np.sum((t - p)**2, axis=1)
        closest_idx = np.argmin(dists)
        closest_target = t[closest_idx]

        preds_flat.append(p)
        targets_flat.append(closest_target)

        # Pixel Error (Euclidean Distance)
        pixel_error = np.sqrt(dists[closest_idx])
        distances.append(pixel_error)

    preds_flat = np.array(preds_flat)
    targets_flat = np.array(targets_flat)

    # R2 Score (averaged over x and y dimensions implicitly)
    r2 = r2_score(targets_flat, preds_flat)
    mean_pixel_error = np.mean(distances)

    return r2, mean_pixel_error

def get_transforms(config=None):
    return transforms.Compose([
        transforms.ToTensor(),
        # Dataset Values
        # mean=[0.46704909205436707, 0.6007168292999268, 0.415838360786438],
        # std=[0.18046113848686218, 0.14500631392002106, 0.19885562360286713]
        # Imgnet
        # mean=[0.485, 0.456, 0.406],
        # std=[0.229, 0.224, 0.225]
        transforms.Normalize(
            mean=[0.46704909205436707, 0.6007168292999268, 0.415838360786438],
            std=[0.18046113848686218, 0.14500631392002106, 0.19885562360286713]
        )
    ])

class FakeRegressionDataset(Dataset):
    """Fake dataset for smoke testing."""
    def __init__(self, size=64):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        # Random image, random class, random target center (within 224x224)
        img = torch.randn(3, 224, 224)
        cls_idx = torch.randint(0, 5, (1,)).item()
        centers = torch.rand(1, 2) * 224
        return img, cls_idx, centers

def load_fake_data(config):
    """Generates fake data loaders for smoke testing."""
    dataset = FakeRegressionDataset(size=128)

    def fake_collate(batch):
        imgs = torch.stack([b[0] for b in batch])
        cls = torch.tensor([b[1] for b in batch])
        targets = [b[2] for b in batch]
        return imgs, cls, targets

    trainloader = DataLoader(dataset, batch_size=config["batch_size"], collate_fn=fake_collate)
    valloader = DataLoader(dataset, batch_size=config["batch_size"], collate_fn=fake_collate)

    return trainloader, valloader

def load_data(config):
    """Loads real data with splits."""
    # 1. Initialize Dataset
    full_dataset = SpqrRegressionSet(
        annotations_file=CONSTANTS["annotations_path"],
        img_dir=CONSTANTS["img_dir"],
        transform=get_transforms(config),
        scale=config["scale"],           # From Search Space
        simplify=CONSTANTS["simplify"]   # Constant
    )

    # 2. Split (Train / Val / Test)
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

    # 3. Create DataLoaders with Custom Collate (should not be needed but we built it anyway)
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

    # We don't return testloader here for Ray training, but could be added if needed
    return trainloader, valloader

# 3. TRAINABLE FUNCTION
def train_regressor(config):
    # 1. Setup Data
    if config["smoke_test"]:
        trainloader, valloader = load_fake_data(config)
    else:
        trainloader, valloader = load_data(config)

    # 2. Setup Model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ConvRegressor(config)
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
            optimizer.zero_grad()
            outputs = model(images)

            # --- Custom Loss: MSE to Closest Target ---
            loss = 0.0
            for i in range(len(outputs)):
                pred = outputs[i]
                true_centers = targets[i].to(device)

                # Find the closest ground truth center using Euclidean distance
                # We use no_grad for the selection phase to save memory/compute
                with torch.no_grad():
                    dists = torch.sum((true_centers - pred)**2, dim=1)
                    min_idx = torch.argmin(dists)

                closest_target = true_centers[min_idx]

                # Compute standard MSE loss against the chosen target
                loss += criterion(pred, closest_target)

            loss = loss / len(outputs) # Mean over batch
            loss.backward()
            optimizer.step()

        # 5. Validation Loop
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for images, class_indices, targets in valloader:
                images = images.to(device)
                outputs = model(images)

                batch_loss = 0.0
                for i in range(len(outputs)):
                    pred = outputs[i]
                    true_centers = targets[i].to(device)
                    dists = torch.sum((true_centers - pred)**2, dim=1)
                    # For validation metric we can keep simpler calculation
                    batch_loss += torch.min(dists)

                val_loss += (batch_loss / len(outputs)).item()
                all_preds.extend(outputs)
                all_targets.extend(targets)

        # 6. Compute Metrics
        avg_val_loss = val_loss / len(valloader)
        r2, pixel_error = calculate_metrics(all_preds, all_targets)

        # 7. Checkpointing
        checkpoint = None
        if CONSTANTS["num_checkpoints_to_keep"] > 0:
            with tune.checkpoint_dir(epoch) as checkpoint_dir:
                path = os.path.join(checkpoint_dir, "checkpoint.pt")
                torch.save((model.state_dict(), optimizer.state_dict()), path)
                checkpoint = tune.Checkpoint.from_directory(checkpoint_dir)

        # 8. Report to Ray
        tune.report(
            {"loss": avg_val_loss, "r2_score": r2, "pixel_error": pixel_error},
            checkpoint=checkpoint
        )

# 4. SEARCH SPACE & MAIN
def get_search_space(smoke_test=False):
    return {
        # --- Model Params ---
        "c": tune.choice([16, 32, 64]), # Used to have 64
        "k1": tune.choice([7]),
        "k3": tune.choice(["same", "lower"]),
        "k5": tune.choice(["same", "lower"]),
        "f1": tune.choice([1, 4]),
        "f2": tune.choice([2, 8]),
        "padding": tune.choice(["same", "valid"]),

        # --- Training Params ---
        "lr": tune.loguniform(1e-4, 1e-2),
        "batch_size": tune.choice([16, 32]),
        "weight_decay": tune.loguniform(1e-5, 1e-3),

        # --- Data Params ---
        "scale": tune.choice([False]), # Hardcoded to True for now
        "random_seed": tune.randint(0, 10000),

        # --- Meta ---
        "smoke_test": smoke_test,
        "max_num_epochs": 2 if smoke_test else 70,
    }

def main():
    # Toggle this to True for a quick test run
    smoke_test = True
    
    search_space = get_search_space(smoke_test)
    
    # Scheduler: Optimizing for R2 Score (Max)
    scheduler = ASHAScheduler(
        max_t=search_space["max_num_epochs"],
        grace_period=CONSTANTS["grace_period"],
        reduction_factor=CONSTANTS["reduction_factor"]
    )

    # Checkpoint Configuration
    num_keep = CONSTANTS["num_checkpoints_to_keep"]
    ckpt_config = tune.CheckpointConfig(
        num_to_keep=num_keep if num_keep > 0 else None,
        checkpoint_score_attribute="r2_score",
        checkpoint_score_order="max"
    )

    run_config = tune.RunConfig(
        name=CONSTANTS["experiment_name"],
        storage_path=CONSTANTS["storage_path"],
        checkpoint_config=ckpt_config
    )

    tuner = tune.Tuner(
        tune.with_resources(
            train_regressor,
            resources={"cpu": CONSTANTS["cpu_usage"], "gpu": CONSTANTS["gpu_usage"]}
        ),
        param_space=search_space,
        tune_config=tune.TuneConfig(
            scheduler=scheduler,
            num_samples=2 if smoke_test else 50, # How many trials to run
            metric="r2_score",
            mode="max",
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
