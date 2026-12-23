import os
import tempfile

import numpy as np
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
from sklearn.metrics import f1_score, confusion_matrix, classification_report
import pandas as pd

# Project Imports
from src.Datasets.spqr_classification_set import SpqrClassificationSet
from src.Utils import data_utils as du
from src.Utils import logging_utils
import logging


class RayTuner:
    """A class for hyperparameter tuning with Ray Tune."""

    def __init__(self, config_path):
        """
        Initialize the RayTuner with a configuration file.

        Args:
            config_path (str): Path to the JSON configuration file.
        """
        self.config_path = config_path
        self.load_configuration()
        self._trainset = None
        self._testset = None
        self._transform = None
        self.idx_to_classes = dict()

    def load_configuration(self):
        """Load configuration from the JSON file."""
        self.run_config = du.load_config(self.config_path)
        self.paths = self.run_config["paths"]
        self.logger = logging_utils.get_simple_logger(
            log_file=self.paths["log_filename"],
            level=logging.DEBUG
        )
        self.annotations_file = self.paths['annotations_file']
        self.img_dir = self.paths['img_dir']
        self.model_dict = self.run_config['model']
        self.ray_config = self.run_config["ray"]
        self.test_ratio = self.run_config["data"]["test_ratio"]
        self.validation_ratio = self.run_config["data"]["validation_ratio"]
        self.random_seed = self.run_config["data"]["random_seed"]
        self.generator = torch.Generator().manual_seed(self.random_seed)

    # ======== DATA AUGMENTATION HELPER METHODS ========

    def get_augmentation_transforms(self, config=None):
        """
        Get data augmentation transforms with parameters from the config.
        """
        # 1. Handle missing config (default values)
        cfg = config if config is not None else {}

        # 2. Extract Affine Params
        p_flip = cfg.get("horizontal_flip_chance", 0.5)
        deg = cfg.get("affine_deg", 15)
        transl = cfg.get("affine_transl", 0.1)

        # Scale safety check (swap if min > max)
        aff_s_min = cfg.get("affine_scale_min", 0.9)
        aff_s_max = cfg.get("affine_scale_max", 1.1)
        if aff_s_min > aff_s_max:
            aff_s_min, aff_s_max = aff_s_max, aff_s_min

        # 3. Extract Color Jitter Params
        j_bri = cfg.get("jitter_brightness", 0.3)
        j_con = cfg.get("jitter_contrast", 0.3)
        j_sat = cfg.get("jitter_saturation", 0.3)
        j_hue = cfg.get("jitter_hue", 0.1)

        # 4. Extract Blur Params
        p_blur = cfg.get("gaussian_blur_p", 0.2)

        # 5. Extract Crop Params
        crop_min = cfg.get("crop_scale_min", 0.8)
        crop_max = cfg.get("crop_scale_max", 1.0)
        if crop_min > crop_max:
            crop_min, crop_max = crop_max, crop_min

        return [
            transforms.RandomHorizontalFlip(p=p_flip),

            # Affine with tuned range
            transforms.RandomAffine(
                degrees=deg,
                translate=(transl, transl),
                scale=(aff_s_min, aff_s_max)
            ),

            # Jitter with tuned intensities
            transforms.ColorJitter(
                brightness=j_bri,
                contrast=j_con,
                saturation=j_sat,
                hue=j_hue
            ),

            # Blur (we don't mess with kernel size since we are not crazy)
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=p_blur),

            # Crop with tuned scale range
            transforms.RandomResizedCrop(224, scale=(crop_min, crop_max)),
        ]

    def combine_transforms(self, base_transform, add_augmentation=False, config=None):
        """
        Combine base transforms with optional augmentations.

        Args:
            base_transform: The base transform (e.g., from model weights)
            add_augmentation (bool): Whether to add augmentation transforms

        Returns:
            transforms.Compose: Combined transform
        """
        transform_list = []

        # If we have a pre-defined transform from model weights
        if hasattr(base_transform, 'transforms'):
            # Extract transforms from the composition
            transform_list.extend(base_transform.transforms)
        elif isinstance(base_transform, transforms.Compose):
            # Already a composition, extract transforms
            transform_list.extend(base_transform.transforms)
        else:
            # Single transform, add it
            transform_list.append(base_transform)

        # If augmentation is enabled, insert augmentation transforms BEFORE ToTensor
        if add_augmentation:
            augmentation_transforms = self.get_augmentation_transforms(config)

            # Find where ToTensor is in the list
            totensor_index = -1
            for i, t in enumerate(transform_list):
                if isinstance(t, transforms.ToTensor):
                    totensor_index = i
                    break

            if totensor_index >= 0:
                # Insert augmentations before ToTensor
                transform_list[totensor_index:totensor_index] = augmentation_transforms
            else:
                # No ToTensor found, add augmentations at the beginning
                transform_list = augmentation_transforms + transform_list

        return transforms.Compose(transform_list)

    # ======== DATA LOADING ========

    def load_data(self, transform=None, use_smoke_test=False, use_data_augmentation=False):
        """
        Create dataloaders for normalized training/test subsets.

        Args:
            transform: Transformations to apply to the data
            use_smoke_test (bool): Whether to use fake data for smoke testing
            use_data_augmentation (bool): Whether to use data augmentation

        Returns:
            tuple: (trainset, testset) or caches them internally if not smoke test
        """
        if use_smoke_test:
            return self._load_test_data(transform=transform)

        # Load real data only once to prevent data leakage
        if self._trainset is None or self._testset is None:
            # Store whether to use augmentation for this run
            self._use_data_augmentation = use_data_augmentation

            with FileLock(os.path.expanduser("~/.data.lock")):
                # Use base transform initially (without augmentation)
                dataset = SpqrClassificationSet(
                    annotations_file=self.annotations_file,
                    img_dir=self.img_dir,
                    transform=transform
                )
                if not self.idx_to_classes:
                    self.idx_to_classes = dataset.idx_to_class
                test_size = int(self.test_ratio * len(dataset))
                train_size = len(dataset) - test_size

                self._trainset, self._testset = random_split(
                    dataset, [train_size, test_size],
                    generator=self.generator
                )
            self._transform = transform
            self.logger.debug(f"Created train/test split: {train_size}/{test_size} samples")
            if use_data_augmentation:
                self.logger.debug("Data augmentation enabled (will be applied during training)")

        return self._trainset, self._testset

    def _load_test_data(self, size=128, image_size=(3, 224, 224), num_classes=5, transform=None):
        """Load fake data for running a quick smoke-test."""
        if transform is None:
            # Without it it complaints about PIL images and stuff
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

    def create_dataloaders(self, trainset, batch_size, num_workers=2):
        """
        Create train/val splits and dataloaders.

        Args:
            trainset: Training dataset
            batch_size (int): Batch size for dataloaders
            num_workers (int): Number of workers for dataloaders

        Returns:
            tuple: (train_loader, val_loader)
        """
        validation_size = int(len(trainset) * self.validation_ratio)
        train_subset, val_subset = random_split(
            trainset, [len(trainset) - validation_size, validation_size],
            generator=self.generator
        )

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

    # ======== MODEL LOADING ========

    def load_model(self):
        """
        Load the model based on configuration.

        Returns:
            tuple: (model, transform)
        """
        model_name = self.model_dict.get('name', "alexnet")
        model_transforms = None

        # Check all models and default to alexnet
        if model_name == "alexnet":
            pretrained = self.model_dict.get('pretrained', False)
            if pretrained:
                model = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)
                # Freeze all convolutional layers (features part of AlexNet)
                for param in model.features.parameters():
                    param.requires_grad = False

                self.logger.debug("Frozen convolutional layers (features) for pretrained model")

                # Log which layers are frozen/trainable
                self.logger.debug("Trainable parameters:")
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        self.logger.debug(f"  {name}")

                # Count trainable parameters
                trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                total_params = sum(p.numel() for p in model.parameters())
                self.logger.debug(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.1f}%)")

            else:
                model = models.alexnet(weights=None)
            #model.classifier[6] = nn.Linear(4096, 5)
            model.classifier[6] = nn.Sequential(
                nn.Linear(4096, 1024),
                nn.ReLU(),
                nn.Linear(1024, 256),
                nn.ReLU(),
                nn.Linear(256, 5)
            )
            model_transforms = models.AlexNet_Weights.DEFAULT.transforms()

        elif model_name == "densenet121":
            pretrained = self.model_dict.get('pretrained', False)
            if pretrained:
                model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
                # Freeze all layers except classifier
                for param in model.parameters():
                    param.requires_grad = False
            else:
                model = models.densenet121(weights=None)

            # Replace classifier
            model.classifier = nn.Linear(1024, 5)
            model_transforms = models.DenseNet121_Weights.DEFAULT.transforms()

        elif model_name == "efficientnet_v2":
            # Using EfficientNet-B0 as v2 small variant
            pretrained = self.model_dict.get('pretrained', False)
            if pretrained:
                model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
                # Freeze all layers except classifier
                for param in model.parameters():
                    param.requires_grad = False
            else:
                model = models.efficientnet_v2_s(weights=None)

            # Replace classifier
            model.classifier[1] = nn.Linear(1280, 5)
            model_transforms = models.EfficientNet_V2_S_Weights.DEFAULT.transforms()

        elif model_name == "mobilenet_v3":
            # Using MobileNetV3 Large
            pretrained = self.model_dict.get('pretrained', False)
            if pretrained:
                model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
                # Freeze all layers except classifier
                for param in model.parameters():
                    param.requires_grad = False
            else:
                model = models.mobilenet_v3_large(weights=None)

            # Replace classifier
            #model.classifier[3] = nn.Linear(1280, 5)
            # Now training a deeper mobilenet
            model.classifier[3] = nn.Sequential(
                nn.Linear(1280, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, 5)
            )

            model_transforms = models.MobileNet_V3_Large_Weights.DEFAULT.transforms()

        elif model_name == "resnet18":
            pretrained = self.model_dict.get('pretrained', False)
            if pretrained:
                model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
                # Freeze all layers except final fc
                for param in model.parameters():
                    param.requires_grad = False
            else:
                model = models.resnet18(weights=None)

            model.fc = nn.Linear(512, 5)
            model_transforms = models.ResNet18_Weights.DEFAULT.transforms()

        else:
            raise ValueError(f"Model {model_name} not supported. Choose from: alexnet, densenet121, efficientnet_v2, mobilenet_v3, resnet18")

        self.logger.debug(f"Loaded model: {model_name} with transform: {model_transforms}")
        return model, model_transforms

    def compute_class_weights(self, dataset):
        """
        Compute class weights using the 'balanced' heuristic:
        Weight = N_samples / (N_classes * N_samples_per_class)
        """
        # 1. Access the optimized targets list directly
        if hasattr(dataset, 'targets'):
            all_labels = torch.tensor(dataset.targets)
        else:
            # Fallback for subsets (which don't copy attributes automatically)
            all_labels = torch.tensor([dataset.dataset.targets[i] for i in dataset.indices])

        # 2. Compute counts and weights
        class_counts = torch.bincount(all_labels).float()
        n_classes = len(class_counts)
        n_samples = len(all_labels)

        class_weights = n_samples / (n_classes * class_counts)
        # Handle potentially missing classes (avoid inf)
        class_weights[class_weights == float('inf')] = 0

        self.logger.debug(f"Class counts: {class_counts.tolist()}")
        self.logger.debug(f"Class weights: {class_weights.tolist()}")

        return class_weights

    # ======== TRAINING FUNCTION ========

    def train_model(self, config):

        net, model_transform = self.load_model()
        self.logger.debug(f"Model transforms: {model_transform}")
        device = config["device"]
        if device == "cuda":
            net = nn.DataParallel(net)
        net.to(device)

        use_class_weighting = config.get("use_class_weighting", False)
        use_data_augmentation = config.get("use_data_augmentation", False)

        if use_class_weighting:
            # Load data to compute class weights
            if config["smoke_test"]:
                # For smoke test, use simple weights
                class_weights = torch.ones(5) / 5
                self.logger.info("Using uniform class weights for smoke test")
            else:
                # Load dataset to compute actual class weights
                trainset, _ = self.load_data(
                    transform=model_transform,
                    use_smoke_test=False,
                    use_data_augmentation=use_data_augmentation
                )
                class_weights = self.compute_class_weights(trainset)
                if class_weights is None:
                    self.logger.warning("Could not compute class weights, using default")
                    class_weights = torch.ones(5) / 5
                else:
                    self.logger.info(f"Using computed class weights: {class_weights.tolist()}")

            criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        else:
            criterion = nn.CrossEntropyLoss()
            self.logger.debug("Class weighting disabled")

        optimizer = optim.SGD(
            net.parameters(),
            lr=config["lr"],
            momentum=config['momentum'],
            weight_decay=config['weight_decay']
        )

        # Load existing checkpoint through `get_checkpoint()` API.
        if tune.get_checkpoint():
            loaded_checkpoint = tune.get_checkpoint()
            with loaded_checkpoint.as_directory() as loaded_checkpoint_dir:
                model_state, optimizer_state = torch.load(
                    os.path.join(loaded_checkpoint_dir, "checkpoint.pt")
                )
                net.load_state_dict(model_state)
                optimizer.load_state_dict(optimizer_state)

        # ======== DATA AUGMENTATION IMPLEMENTATION ========
        # Data setup
        if config["smoke_test"]:
            # This does not get generated during smoke test
            self.idx_to_classes = {i: f"class_{i}" for i in range(5)}
            trainset, _ = self._load_test_data(transform=model_transform)
        else:
            # Create combined transform with augmentation if needed
            if use_data_augmentation:
                combined_transform = self.combine_transforms(
                    model_transform,
                    config=config,
                    add_augmentation=True
                )
                self.logger.debug("Using combined transform with augmentation")
            else:
                combined_transform = model_transform
                self.logger.debug("Using base transform (no augmentation)")

            trainset, _ = self.load_data(
                transform=combined_transform,
                use_smoke_test=False,
                use_data_augmentation=use_data_augmentation
            )

        train_loader, val_loader = self.create_dataloaders(
            trainset,
            config["batch_size"],
            num_workers=0 if config["smoke_test"] else 8
        )

        for epoch in range(config["max_num_epochs"]):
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

            all_predictions = []
            all_labels = []

            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = net(inputs)
                    val_loss += criterion(outputs, labels).item()
                    _, predicted = outputs.max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()
                    # Store for metrics calculation
                    all_predictions.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

            # F1 Score (macro average)
            f1 = f1_score(all_labels, all_predictions, average='macro', zero_division=0)

            # Per-class F1 scores
            f1_per_class = f1_score(all_labels, all_predictions, average=None, zero_division=0)

            # Confusion matrix
            cm = confusion_matrix(all_labels, all_predictions)

            # Calculate metrics per class
            cm_diag = cm.diagonal()
            cm_row_sums = cm.sum(axis=1)
            cm_col_sums = cm.sum(axis=0)

            # Avoid division by zero
            with np.errstate(divide='ignore', invalid='ignore'):
                precision_per_class = np.where(cm_col_sums > 0, cm_diag / cm_col_sums, 0)
                recall_per_class = np.where(cm_row_sums > 0, cm_diag / cm_row_sums, 0)

            # Report metrics
            metrics = {
                "loss": val_loss / len(val_loader),
                "accuracy": correct / total,
                "f1_score": float(f1),
            }

            # Add per-class F1 scores
            for i, f1_class in enumerate(f1_per_class):
                metrics[f"f1_class_{self.idx_to_classes.get(i,i)}"] = float(f1_class)

            # Add per-class precision and recall
            for i, (prec, rec) in enumerate(zip(precision_per_class, recall_per_class)):
                metrics[f"precision_class_{self.idx_to_classes.get(i,i)}"] = float(prec)
                metrics[f"recall_class_{self.idx_to_classes.get(i,i)}"] = float(rec)

            # Here we save a checkpoint. It is automatically registered with
            # Ray Tune and will potentially be accessed through in ``get_checkpoint()``
            # in future iterations.
            # Note to save a file-like checkpoint, you still need to put it under a directory
            # to construct a checkpoint.
            with tempfile.TemporaryDirectory() as temp_checkpoint_dir:
                state_dict = net.state_dict()
                path = os.path.join(temp_checkpoint_dir, "checkpoint.pt")
                torch.save(
                    (state_dict, optimizer.state_dict()), path
                )

                # Save confusion matrix as numpy array if not empty
                if cm.size > 0:
                    cm_path = os.path.join(temp_checkpoint_dir, "confusion_matrix.npy")
                    np.save(cm_path, cm)

                checkpoint = tune.Checkpoint.from_directory(temp_checkpoint_dir)
                tune.report(metrics, checkpoint=checkpoint)


        self.logger.info("Finished Training!")

    def test_best_model(self, best_result, smoke_test=False):

        best_trained_model, transform = self.load_model()
        device = best_result.config["device"]
        if device == "cuda":
            best_trained_model = nn.DataParallel(best_trained_model)
        best_trained_model.to(device)

        checkpoint_path = os.path.join(best_result.checkpoint.to_directory(), "checkpoint.pt")

        # Try to load confusion matrix if it exists
        cm_path = os.path.join(best_result.checkpoint.to_directory(), "confusion_matrix.npy")
        confusion_matrix_data = None
        if os.path.exists(cm_path):
            confusion_matrix_data = np.load(cm_path)

        model_state, _optimizer_state = torch.load(checkpoint_path)
        best_trained_model.load_state_dict(model_state)

        if smoke_test:
            _trainset, testset = self._load_test_data(transform=transform)
        else:
            # Use the cached test set to prevent data leakage
            if self._testset is None:
                self.load_data(transform=transform, use_smoke_test=False)
            testset = self._testset

        testloader = torch.utils.data.DataLoader(
            testset, batch_size=32, shuffle=False, num_workers=2
        )

        correct = 0
        total = 0
        all_predictions = []
        all_labels = []

        best_trained_model.eval()
        with torch.no_grad():
            for data in testloader:
                images, labels = data
                images, labels = images.to(device), labels.to(device)
                outputs = best_trained_model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # Calculate comprehensive metrics
        accuracy = correct / total
        # F1 Scores
        f1_macro = f1_score(all_labels, all_predictions, average='macro', zero_division=0)
        f1_micro = f1_score(all_labels, all_predictions, average='micro', zero_division=0)
        f1_weighted = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
        f1_per_class = f1_score(all_labels, all_predictions, average=None, zero_division=0)

        # Confusion Matrix
        test_cm = confusion_matrix(all_labels, all_predictions)

        # Precision, Recall per class
        cm_diag = test_cm.diagonal()
        cm_row_sums = test_cm.sum(axis=1)
        cm_col_sums = test_cm.sum(axis=0)

        with np.errstate(divide='ignore', invalid='ignore'):
            precision_per_class = np.where(cm_col_sums > 0, cm_diag / cm_col_sums, 0)
            recall_per_class = np.where(cm_row_sums > 0, cm_diag / cm_row_sums, 0)

        # Classification report
        class_report = classification_report(
            all_labels, all_predictions,
            output_dict=True,
            zero_division=0
        )

        # Log detailed metrics
        print("=" * 60)
        self.logger.info("BEST MODEL COMPREHENSIVE TEST METRICS")
        print("=" * 60)
        self.logger.info(f"Accuracy: {accuracy:.4f}")
        self.logger.info(f"F1 Macro: {f1_macro:.4f}")
        self.logger.info(f"F1 Micro: {f1_micro:.4f}")
        self.logger.info(f"F1 Weighted: {f1_weighted:.4f}")

        self.logger.info("\nPer-class F1 Scores:")
        for i, f1 in enumerate(f1_per_class):
            self.logger.info(f"  Class {self.idx_to_classes.get(i,i)}: {f1:.4f}")

        self.logger.info("\nPer-class Precision:")
        for i, prec in enumerate(precision_per_class):
            self.logger.info(f"  Class {self.idx_to_classes.get(i,i)}: {prec:.4f}")

        self.logger.info("\nPer-class Recall:")
        for i, rec in enumerate(recall_per_class):
            self.logger.info(f"  Class {self.idx_to_classes.get(i,i)}: {rec:.4f}")

        self.logger.info(f"\nConfusion Matrix:\n{test_cm}\n")

        # Save confusion matrix to file
        cm_save_path = os.path.join(
            os.path.dirname(self.paths["log_dir"]),
            "best_model_confusion_matrix.npy"
        )
        np.save(cm_save_path, test_cm)
        self.logger.info(f"Confusion matrix saved to: {cm_save_path}")

        # Save detailed report to CSV
        report_df = pd.DataFrame(class_report).transpose()
        report_save_path = os.path.join(
            os.path.dirname(self.paths["log_dir"]),
            "best_model_classification_report.csv"
        )
        report_df.to_csv(report_save_path)
        self.logger.info(f"Classification report saved to: {report_save_path}")

        # Print summary
        print(f"Best trial test set accuracy: {accuracy:.4f}")
        print(f"Best trial test set F1 Macro: {f1_macro:.4f}")

        return {
            "accuracy": accuracy,
            "f1_macro": f1_macro,
            "f1_micro": f1_micro,
            "f1_weighted": f1_weighted,
            "confusion_matrix": test_cm,
            "predictions": all_predictions,
            "labels": all_labels
        }

    def get_search_space(self, smoke_test=False):
        """
        Get the search space configuration for Ray Tune.

        Args:
            smoke_test (bool): Whether to run in smoke test mode

        Returns:
            dict: Search space configuration
        """
        config = {
            "lr": tune.loguniform(1e-3, 1e-2),
            "batch_size": tune.choice([32, 64]),
            'momentum': tune.uniform(0.5, 0.7),
            'weight_decay': tune.loguniform(1e-7, 1e-5),
            "use_class_weighting": tune.choice([True, False]),
            "use_data_augmentation": tune.choice([True, False]),

            # --- AUGMENTATION PARAMS ---
            # Affine
            "horizontal_flip_chance": tune.uniform(0.3, 0.7),
            "affine_deg": tune.uniform(10, 30),
            "affine_transl": tune.uniform(0.05, 0.2),
            "affine_scale_min": tune.uniform(0.8, 0.95),
            "affine_scale_max": tune.uniform(1.0, 1.2),

            # Color Jitter
            "jitter_brightness": tune.uniform(0.1, 0.5),
            "jitter_contrast": tune.uniform(0.1, 0.5),
            "jitter_saturation": tune.uniform(0.1, 0.5),
            "jitter_hue": tune.uniform(0.0, 0.1),

            # Blur
            "gaussian_blur_p": tune.uniform(0.1, 0.3),

            # Resized Crop
            "crop_scale_min": tune.uniform(0.5, 0.8),
            "crop_scale_max": tune.uniform(0.8, 1.0),
            # ---------------------------

            "smoke_test": smoke_test,
            "num_trials": 2 if smoke_test else self.ray_config["num_trials"],
            "max_num_epochs": 2 if smoke_test else self.ray_config["num_epochs"],
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        }
        return config

    # ======== MAIN RUN METHOD ========

    def run(self, smoke_test=False):
        """
        Run the hyperparameter tuning.

        Args:
            smoke_test (bool): Whether to run in smoke test mode
        """
        config = self.get_search_space(smoke_test)

        # Trying not to overflow my pc with 300000 configs
        ckpt_config = tune.CheckpointConfig(
            num_to_keep=self.ray_config["max_checkpoints"],
            checkpoint_score_attribute="f1_score",
            checkpoint_score_order="max"
        )

        scheduler = ASHAScheduler(
            time_attr="training_iteration",
            max_t=config["max_num_epochs"],
            grace_period=self.ray_config["grace_period"],
            reduction_factor=self.ray_config["reduction_factor"]
        )

        tuner = tune.Tuner(
            tune.with_resources(
                tune.with_parameters(self.train_model),
                resources={"cpu": self.ray_config["cpu_usage"], "gpu": self.ray_config["gpu_usage"]}
            ),
            tune_config=tune.TuneConfig(
                metric="f1_score",
                mode="max",
                scheduler=scheduler,
                num_samples=config["num_trials"],
            ),
            run_config=tune.RunConfig(
                name=self.ray_config["experiment_name"],
                storage_path=self.ray_config["storage_path"],
                checkpoint_config=ckpt_config
            ),
            param_space=config,
        )
        results = tuner.fit()

        best_result = results.get_best_result("f1_score", "max")

        self.logger.info(f"Best trial config: {best_result.config}")
        self.logger.info(f"Best trial final validation loss: {best_result.metrics['loss']}")
        self.logger.info(f"Best trial final validation accuracy: {best_result.metrics['accuracy']}")

        # Log F1 score if available
        if 'f1_score' in best_result.metrics:
            self.logger.info(f"Best trial final validation F1 score: {best_result.metrics['f1_score']}")

        # Test with comprehensive metrics
        test_results = self.test_best_model(best_result, smoke_test=smoke_test)

        return best_result, test_results


# ======== MAIN ========
def main():
    """Main function to run the RayTuner."""
    # You can change this path as needed
    config_path = "rayconfig.json"

    # Create and run the tuner
    tuner = RayTuner(config_path)

    # Check if we should run smoke test from config
    smoke_test = tuner.ray_config.get("smoke_testing", False)

    # Run the tuning
    tuner.run(smoke_test=smoke_test)


if __name__ == "__main__":
    main()
