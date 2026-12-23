# General Imports
from pandas import test
from torch.utils.data import DataLoader, random_split
import torch.nn as nn
import torch
from torchvision import models
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
import logging
import json  # Add this import
import os

# Project Imports
from src.Datasets.spqr_classification_set import SpqrClassificationSet
from src.Utils import data_utils as du
from src.Utils import logging_utils
from src.Utils import plot_utils

# ======== LOAD CONFIG ========
config = du.load_config("config.json")

# ======== SETUP LOGGER ========
logger = logging_utils.get_simple_logger(log_file=config["paths"]["log_file"], level=logging.DEBUG)
device = du.load_device()
logger.debug(f"Using device: {device}")

# ======== MODEL SETUP ========
model_config = config["model"]
# FREEZE CONVOLUTIONAL LAYERS WHEN USING PRETRAINED WEIGHTS
if model_config["pretrained"]:
    model = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)
    # Freeze all convolutional layers (features part of AlexNet)
    for param in model.features.parameters():
        param.requires_grad = False

    logger.info("Frozen convolutional layers (features) for pretrained model")

    # Log which layers are frozen/trainable
    logger.debug("Trainable parameters:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            logger.info(f"  {name}")

    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.1f}%)")

else:
    model = models.alexnet(weights=None)

preprocessing = models.AlexNet_Weights.DEFAULT.transforms()
model.classifier[6] = nn.Linear(4096, model_config["num_classes"])
model = model.to(device)
logger.debug(f"Model structure: \n {model} \n")

# ======== DATA PREPARATION ========
dataset = SpqrClassificationSet(
    annotations_file=config["paths"]["annotations_file"],
    img_dir=config["paths"]["img_dir"],
    transform=preprocessing
)

split_ratios = config["data"]["split_ratios"]
train_size = int(split_ratios[0] * len(dataset))
val_size = int(split_ratios[1] * len(dataset))
test_size = len(dataset) - train_size - val_size

train_set, val_set, test_set = random_split(
    dataset, [train_size, val_size, test_size]
)

logger.debug(f"Dataset split: {len(train_set)} train, {len(val_set)} val, {len(test_set)} test")

batch_size = config["data"]["batch_size"]
num_workers = config["data"]["num_workers"]

trainloader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
valloader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
testloader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

# ======== TRAINING SETUP ========
criterion = nn.CrossEntropyLoss()

training_config = config["training"]
optimizer_config = training_config.get("optimizer", "adam")
if optimizer_config.lower() == "adam":
    optimizer = optim.Adam(
        model.parameters(),
        lr=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"]
    )
elif optimizer_config.lower() == "sgd":
    optimizer = optim.SGD(
        model.parameters(),
        lr=training_config["learning_rate"],
        momentum=training_config.get("momentum", 0.9),
        weight_decay=training_config["weight_decay"]
    )
else:
    logger.warning("Could not read optimizer config properly: defaulting to Adam")
    optimizer = optim.Adam(model.parameters(), lr=training_config["learning_rate"])

scheduler_config = training_config["scheduler"]
scheduler = ReduceLROnPlateau(
    optimizer,
    mode=scheduler_config["mode"],
    factor=scheduler_config["factor"],
    patience=scheduler_config["patience"]
)

# ======== TRACKING VARIABLES ========
train_losses = []
val_losses = []
val_accuracies = []
best_val_loss = float('inf')
best_epoch = 0

early_stopping_config = config["early_stopping"]
patience = early_stopping_config["patience"]
patience_counter = 0
val_class_accuracies = []

epochs = training_config["epochs"]
saved_model_name = config["paths"]["model_save_path"]

# ======== TRAINING LOOP ========
print("\n" + "="*50)
logger.info("Starting Training")
print("="*50)

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    total_batches = 0

    # Training phase
    for i, data in enumerate(trainloader, 0):
        inputs, labels = data
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        total_batches += 1

    # Calculate average training loss for the epoch
    avg_train_loss = running_loss / total_batches
    train_losses.append(avg_train_loss)

    # Validation phase
    model.eval()
    num_classes = model_config["num_classes"]
    class_correct = [0] * num_classes
    class_total = [0] * num_classes
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in valloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            for i in range(len(labels)):
                label = labels[i]
                pred = predicted[i]
                if label < num_classes:
                    class_total[label] += 1
                    if pred == label:
                        class_correct[label] += 1

    avg_val_loss = val_loss / len(valloader)
    val_accuracy = 100 * correct / total
    val_losses.append(avg_val_loss)
    val_accuracies.append(val_accuracy)

    per_class_accuracies = []
    for i in range(num_classes):
        if class_total[i] > 0:
            acc = 100 * class_correct[i] / class_total[i]
        else:
            acc = 0.0
        per_class_accuracies.append(acc)

    val_class_accuracies.append(per_class_accuracies)

    # Update learning rate scheduler
    scheduler.step(avg_val_loss)

    # Print epoch statistics
    logger.info(f"\nEpoch {epoch+1:2d}/{epochs}")
    logger.info(f"  Train Loss: {avg_train_loss:.6f}")
    logger.info(f"  Val Loss:   {avg_val_loss:.6f}")
    logger.info(f"  Val Acc:    {val_accuracy:.2f}%")
    logger.info(f"  LR:         {optimizer.param_groups[0]['lr']:.6f}")

    # Save best model
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        best_epoch = epoch + 1
        patience_counter = 0

        # Save the model
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': avg_val_loss,
            'val_accuracy': val_accuracy,
            'config': config  # Save config with model
        }, saved_model_name)
        logger.debug(f"Saved best model (loss: {avg_val_loss:.6f})")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            logger.info(f"\nEarly stopping triggered at epoch {epoch+1}")
            logger.info(f"No improvement for {patience} epochs")
            break

# ======== FINAL EVALUATION ========
print("\n" + "="*50)
logger.info("Training Complete")
print("="*50)

# Load best model for final evaluation
checkpoint = torch.load(saved_model_name)
model.load_state_dict(checkpoint['model_state_dict'])
logger.info(f"Loaded best model from epoch {checkpoint['epoch']+1}")

# Evaluate on test set
model.eval()
test_loss = 0.0
test_correct = 0
test_total = 0
class_correct = [0] * model_config["num_classes"]
class_total = [0] * model_config["num_classes"]

with torch.no_grad():
    for inputs, labels in testloader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        test_loss += loss.item()

        _, predicted = torch.max(outputs.data, 1)
        test_total += labels.size(0)
        test_correct += (predicted == labels).sum().item()

        # Per-class accuracy
        for i in range(len(labels)):
            label = labels[i]
            pred = predicted[i]
            if label < model_config["num_classes"]:
                class_total[label] += 1
                if pred == label:
                    class_correct[label] += 1

logger.info(f"\nFinal Test Results:")
logger.info(f"  Test Loss:    {test_loss/len(testloader):.6f}")
logger.info(f"  Test Accuracy: {100 * test_correct / test_total:.2f}%")
logger.info(f"  Best epoch was: {best_epoch} with val loss: {best_val_loss:.6f}")

# Per-class accuracy
test_class_accuracy = dict()
logger.info("\nPer-class accuracy:")
for i in range(model_config["num_classes"]):
    class_name = dataset.decode_class(i)
    if class_total[i] > 0:
        accuracy = 100 * class_correct[i] / class_total[i]
        test_class_accuracy[class_name] = accuracy
        logger.info(f"  Class {i} ({dataset.decode_class(i)}): {accuracy:.1f}% ({class_correct[i]}/{class_total[i]})")
    else:
        test_class_accuracy[class_name] = 0

# ======== PLOT RESULTS ========
plotting_config = config["plotting"]
figsize = tuple(plotting_config["figsize"])
dpi = plotting_config["dpi"]
plot_name = config["paths"]["plot_save_path"]

#fig = plot_utils.loss_plot(train_losses, val_losses, val_accuracies, config, figsize)
fig = plot_utils.complete_classifier_plot(train_losses, val_losses, val_accuracies, val_class_accuracies, dataset.idx_to_class, test_class_accuracy, config, figsize)

plt.savefig(plot_name, dpi=dpi, bbox_inches='tight')
plt.show()

logger.debug(f"\nTraining results saved to {plot_name}")
logger.debug(f"Config used: {json.dumps(config, indent=2)}")
