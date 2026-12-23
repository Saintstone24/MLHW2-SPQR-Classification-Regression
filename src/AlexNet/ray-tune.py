# ======== IMPORTS

import os
import tempfile

import numpy as np
from pyarrow import logging_memory_pool
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from filelock import FileLock
from torch.utils.data import random_split
from torchvision import models

from ray import tune
from ray.tune.schedulers import ASHAScheduler

# Project Imports
from src.Datasets.spqr_classification_set import SpqrClassificationSet
from src.Utils import data_utils as du
from src.Utils import logging_utils
from src.Utils import plot_utils
import logging
from src.local_paths import RAY_STORAGE_PATH

# ======= NEEDED CONFIGS ============
user_config = du.load_config()
logger = logging_utils.get_simple_logger(log_file="ray-tune.log", level=logging.DEBUG)
annotations_file = user_config['paths']['annotations_file']
img_dir = user_config['paths']['img_dir']
model_dict = user_config['model']
# ======== DATA_LOADERS
def load_data(annotations_file, img_dir, data_dir="./data", transform=None, train_ratio=0.7):
    """Create dataloaders for normalized CIFAR10 training/test subsets."""
    if(transform is None):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
    # We add FileLock here because multiple workers will want to
    # download data, and this may cause overwrites since
    # DataLoader is not threadsafe.
    with FileLock(os.path.expanduser("~/.data.lock")):
        dataset = SpqrClassificationSet(
            annotations_file=annotations_file,
            img_dir=img_dir,
            transform=transform
        )
        train_size = int(train_ratio*len(dataset))
        test_size = len(dataset) - train_size

        trainset, testset = random_split(
            dataset, [train_size, test_size]
        )
    return trainset, testset

def create_dataloaders(trainset, batch_size, num_workers=2, trainratio = 0.8):
    """Create train/val splits and dataloaders."""
    train_size = int(len(trainset) * trainratio)
    train_subset, val_subset = random_split(
        trainset, [train_size, len(trainset) - train_size])

    train_loader = torch.utils.data.DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )
    val_loader = torch.utils.data.DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    return train_loader, val_loader
# ======== TEST LOADER
def load_test_data(size=128, image_size=(3,224,224), num_classes=5, transform=None):
    # Load fake data for running a quick smoke-test.
    if(transform is None):
        transform = transforms.ToTensor()
    trainset = torchvision.datasets.FakeData(
        size=size,
        image_size=image_size,
        num_classes=num_classes,
        transform=transform
    )
    testset = torchvision.datasets.FakeData(
        size=size,
        image_size=image_size,
        num_classes=num_classes,
        transform=transform
    )
    return trainset, testset
# ======== LOAD_MODEL
def load_model(model_config):
    model_name = model_config.get('name', "alexnet")
    transforms = None
    # Check all models and default to alexnet
    if(False):
        pass
    else:
        pretrained = model_config.get('pretrained', False)
        if pretrained:
            model = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)
            # Freeze all convolutional layers (features part of AlexNet)
            for param in model.features.parameters():
                param.requires_grad = False

            logger.debug("Frozen convolutional layers (features) for pretrained model")

            # Log which layers are frozen/trainable
            logger.debug("Trainable parameters:")
            for name, param in model.named_parameters():
                if param.requires_grad:
                    logger.debug(f"  {name}")

            # Count trainable parameters
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in model.parameters())
            logger.debug(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.1f}%)")

        else:
            model = models.alexnet(weights=None)
        transforms = models.AlexNet_Weights.DEFAULT.transforms()
    logger.debug(f"Returning model {model} and transform {transforms}")
    return model, transforms

# ======== TRAIN FUNCTION
def train_model(config):
    net, transform = load_model(model_dict)
    logger.debug(f"Model transforms: {transforms}")  # Debug line
    device = config["device"]
    if device == "cuda":
        net = nn.DataParallel(net)
    net.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=config["lr"], momentum=config['momentum'], weight_decay=config['weight_decay'])

    # Load existing checkpoint through `get_checkpoint()` API.
    if tune.get_checkpoint():
        loaded_checkpoint = tune.get_checkpoint()
        with loaded_checkpoint.as_directory() as loaded_checkpoint_dir:
            model_state, optimizer_state = torch.load(
                os.path.join(loaded_checkpoint_dir, "checkpoint.pt")
            )
            net.load_state_dict(model_state)
            optimizer.load_state_dict(optimizer_state)

    # Data setup
    if config["smoke_test"]:
        trainset, _ = load_test_data(transform=transform)
    else:
        trainset, _ = load_data(annotations_file=annotations_file, img_dir=img_dir, transform=transform)
    train_loader, val_loader = create_dataloaders(
        trainset,
        config["batch_size"],
        num_workers=0 if config["smoke_test"] else 8
    )

    for epoch in range(config["max_num_epochs"]):  # loop over the dataset multiple times
        net.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            # forward + backward + optimize
            optimizer.zero_grad()  # reset gradients
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # Validation
        net.eval()
        val_loss = 0.0
        correct = total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = net(inputs)
                val_loss += criterion(outputs, labels).item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        # Report metrics
        metrics = {
            "loss": val_loss / len(val_loader),
            "accuracy": correct / total,
        }

        # Here we save a checkpoint. It is automatically registered with
        # Ray Tune and will potentially be accessed through in ``get_checkpoint()``
        # in future iterations.
        # Note to save a file-like checkpoint, you still need to put it under a directory
        # to construct a checkpoint.
        with tempfile.TemporaryDirectory() as temp_checkpoint_dir:
            path = os.path.join(temp_checkpoint_dir, "checkpoint.pt")
            torch.save(
                (net.state_dict(), optimizer.state_dict()), path
            )
            checkpoint = tune.Checkpoint.from_directory(temp_checkpoint_dir)
            tune.report(metrics, checkpoint=checkpoint)
    print("Finished Training!")
# ======== TESTING
def test_best_model(best_result, smoke_test=False):
    best_trained_model, transform = load_model(model_dict)
    device = best_result.config["device"]
    if device == "cuda":
        best_trained_model = nn.DataParallel(best_trained_model)
    best_trained_model.to(device)

    checkpoint_path = os.path.join(best_result.checkpoint.to_directory(), "checkpoint.pt")

    model_state, _optimizer_state = torch.load(checkpoint_path)
    best_trained_model.load_state_dict(model_state)

    if smoke_test:
        _trainset, testset = load_test_data(transform=transform)
    else:
        # HACK: This may be a problem since the split is random: we may end up with elements of the test set which should be not taken from here
        _trainset, testset = load_data(annotations_file=annotations_file, img_dir=img_dir, transform=transform)

    testloader = torch.utils.data.DataLoader(
        testset, batch_size=4, shuffle=False, num_workers=2
    )

    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = best_trained_model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    print(f"Best trial test set accuracy: {correct / total}")
# ======== SEARCH SPACE CONFIGURATION
SMOKE_TEST = False
config = {
    "lr": tune.loguniform(1e-4, 1e-1),
    "batch_size": tune.choice([32, 64, 128]),
    'momentum' : tune.uniform(0.5, 0.99),
    'weight_decay' : tune.loguniform(1e-5, 1e-2),
    "smoke_test": SMOKE_TEST,
    "num_trials": 64 if not SMOKE_TEST else 2,
    "max_num_epochs": 30 if not SMOKE_TEST else 2,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}
# ======== MAIN
def main(config, gpus_per_trial=1):

    # Trying not to overflow my pc with 300000 configs
    ckpt_config = tune.CheckpointConfig(
    num_to_keep=3,
    checkpoint_score_attribute="loss",
    checkpoint_score_order="min"
    )

    scheduler = ASHAScheduler(
        time_attr="training_iteration",
        max_t=config["max_num_epochs"],
        grace_period=1,
        reduction_factor=2)

    tuner = tune.Tuner(
        tune.with_resources(
            tune.with_parameters(train_model),
            resources={"cpu": 5, "gpu": gpus_per_trial}
        ),
        tune_config=tune.TuneConfig(
            metric="loss",
            mode="min",
            scheduler=scheduler,
            num_samples=config["num_trials"],
        ),
        run_config=tune.RunConfig(
            name="AlexNetTuning",
            storage_path=RAY_STORAGE_PATH,
            checkpoint_config=ckpt_config
        ),
        param_space=config,
    )
    results = tuner.fit()

    best_result = results.get_best_result("loss", "min")

    logger.info(f"Best trial config: {best_result.config}")
    logger.info(f"Best trial final validation loss: {best_result.metrics['loss']}")
    logger.info(f"Best trial final validation accuracy: {best_result.metrics['accuracy']}")

    test_best_model(best_result, smoke_test=config["smoke_test"])

main(config, gpus_per_trial=0.45 if torch.cuda.is_available() else 0)
