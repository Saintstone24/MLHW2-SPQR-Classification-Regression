import os
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from ray import tune
from ray.tune import Result

import src.ClassificationTuning.raytuner as rt
import src.Utils.data_utils as du

# 1. Reload the tuner
tunerun = rt.RayTuner("../ClassificationTuning/rayconfig.json")
run_config = du.load_config("../ClassificationTuning/rayconfig.json")

tunerun.load_configuration()
print("rt config loaded")

storage_path = run_config["ray"]["storage_path"]
exp_name = run_config["ray"]["experiment_name"]
experiment_path = os.path.join(storage_path, exp_name)

# Restore the tuner
restored_tuner = tune.Tuner.restore(experiment_path, trainable=tunerun.train_model)
result_grid = restored_tuner.get_results()

# Get the best result object
best_result_f1: Result = result_grid.get_best_result(metric="f1_score", mode="max")

# Load model architecture
model, transform = tunerun.load_model()
model = nn.DataParallel(model)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"loaded model structure:\n{model}\n")

# Manually load weights for Saliency Map generation
with best_result_f1.checkpoint.as_directory() as checkpoint_dir:
    model_state, optimizer_state = torch.load(
        os.path.join(checkpoint_dir, "checkpoint.pt"),
        map_location=device
    )
    model.load_state_dict(model_state)
    print("model state dict loaded")

# 2. Extract test set
print("\n--- extracting test set ---")
tunerun.load_data(transform=transform, use_smoke_test=False)

if not tunerun.idx_to_classes and hasattr(tunerun._testset, 'dataset'):
    tunerun.idx_to_classes = tunerun._testset.dataset.idx_to_class

print("\n--- Evaluating Best Model ---")
results_dict = tunerun.test_best_model(best_result_f1, smoke_test=False)

# 4. Propagate the gradient to the image to get the saliency map
def get_saliency_map(model, image_tensor, device):
    model.eval()
    image = image_tensor.clone().detach().to(device)
    image.requires_grad_()

    output = model(image.unsqueeze(0))
    score_max_index = output.argmax()
    score_max = output[0, score_max_index]

    model.zero_grad()
    score_max.backward()

    gradients = image.grad.data
    saliency, _ = torch.max(gradients.abs(), dim=0)
    return saliency.cpu().numpy(), score_max_index.item()

def denormalize(tensor):
    t = tensor.permute(1, 2, 0).numpy()
    t = (t - t.min()) / (t.max() - t.min())
    return t

# 5. Pick one random image per class
target_classes = set(tunerun.idx_to_classes.keys())
found_images = {}

indices = list(range(len(tunerun._testset)))
random.shuffle(indices)

for idx in indices:
    img, label = tunerun._testset[idx]
    lbl = label.item() if isinstance(label, torch.Tensor) else label

    if lbl in target_classes and lbl not in found_images:
        found_images[lbl] = img

    if len(found_images) == len(target_classes):
        break

sorted_labels = sorted(found_images.keys())

# 6. Plot everything
fig = plt.figure(figsize=(30,30))

gs = gridspec.GridSpec(5, 3, figure=fig, width_ratios=[1, 1, 2.0], wspace=0.5, hspace=0.3)

for i, lbl in enumerate(sorted_labels):
    img_tensor = found_images[lbl]
    class_name = tunerun.idx_to_classes.get(lbl, str(lbl))

    saliency, pred_idx = get_saliency_map(model, img_tensor, device)
    pred_name = tunerun.idx_to_classes.get(pred_idx, str(pred_idx))

    # Original Image
    ax_img = fig.add_subplot(gs[i, 0])
    ax_img.imshow(denormalize(img_tensor))

    if i == 0: ax_img.set_title("Original Image", fontsize=16, fontweight='bold', pad=10)

    # Labels
    ax_img.set_ylabel(f"True: {class_name}\nPred: {pred_name}", fontsize=12, rotation=90, labelpad=15, va='center')
    ax_img.set_xticks([])
    ax_img.set_yticks([])

    # Saliency Map
    ax_sal = fig.add_subplot(gs[i, 1])
    ax_sal.imshow(saliency, cmap='plasma')
    if i == 0: ax_sal.set_title("Saliency Map", fontsize=16, fontweight='bold', pad=10)
    ax_sal.axis('off')

# Model stats

# 1. Confusion Matrix
ax_cm = fig.add_subplot(gs[0:3, 2])
cm = results_dict["confusion_matrix"]

with np.errstate(divide='ignore', invalid='ignore'):
    norm_matrix = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    norm_matrix = np.nan_to_num(norm_matrix)

labels = [tunerun.idx_to_classes.get(i, i) for i in range(cm.shape[0])]

# Trying to keep everything readable
sns.heatmap(
    norm_matrix,
    annot=cm,
    fmt='d',
    cmap='Blues',
    ax=ax_cm,
    xticklabels=labels,
    yticklabels=labels,
    annot_kws={"size": 14},
    cbar=False,
    square=True # Ensures the matrix doesn't get stretched strangely
)
ax_cm.set_title("Confusion Matrix", fontsize=14, fontweight='bold', pad=15)
ax_cm.set_xlabel("Predicted", fontsize=12)
ax_cm.set_ylabel("True", fontsize=12)
ax_cm.tick_params(axis='both', which='major', labelsize=12)

# 2. Matrix
ax_metrics = fig.add_subplot(gs[3:5, 2])
ax_metrics.axis('off')

metrics_text = (
    f"Model Metrics\n"
    f"----------------------------\n"
    f"Accuracy:    {results_dict['accuracy']:.4f}\n"
    f"F1 Macro:    {results_dict['f1_macro']:.4f}\n"
    f"F1 Micro:    {results_dict['f1_micro']:.4f}\n"
    f"F1 Weighted: {results_dict['f1_weighted']:.4f}\n\n"
    f"Model Name:  {run_config['model']['name']}\n"
    f"Pretrained:  {run_config['model']['pretrained']}"
)

ax_metrics.text(0.50, 0.50, metrics_text,
                ha='center', va='center',
                fontsize=15, family='monospace',
                bbox=dict(boxstyle="round,pad=1", fc="#f0f0f0", ec="black", alpha=0.8))

print("Displaying results plot...")
plt.show()
