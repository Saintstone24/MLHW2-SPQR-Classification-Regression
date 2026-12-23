import torch
import torch.nn as nn

class ConvSmall(nn.Module):
    """
    A smaller version of the ConvRegressor, intended for use in an ensemble.
    Drops Conv2 and Conv4. Keeps Conv1(k1), Conv3(k3), Conv5(k5).
    """
    def __init__(self, config):
        super(ConvSmall, self).__init__()

        # --- 1. Resolve Hyperparameters ---
        c = config["c"]
        k1 = config["k1"]

        # Resolve k3
        k3 = k1 if config["k3"] == "same" else k1 - 2

        # Resolve k5
        k5 = k3 if config["k5"] == "same" else k3 - 2

        f1 = config["f1"]
        f2 = config["f2"]

        # Get because maybe i made a last minute mistake and did not implement it correctly
        padding = config.get("padding", "same")

        # --- 2. Define Layers ---
        def conv_block(in_c, out_c, k):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=k, padding=padding),
                nn.BatchNorm2d(out_c),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)
            )

        # 3 Convolutional Layers (Dropped 2 and 4 from original)
        # Channels grow: c -> 2c -> 4c
        self.features = nn.Sequential(
            conv_block(3, c, k1),         # Conv1
            # Dropped Conv2
            conv_block(c, c*2, k3),       # Conv3 (Input c -> Output 2c)
            # Dropped Conv4
            conv_block(c*2, c*4, k5)     # Conv5 (Input 2c -> Output 4c)
        )

        # Regression Head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        input_units = c * 4
        u1 = int(input_units / f1)
        u2 = int(u1 / f2)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_units, u1),
            nn.ReLU(),
            nn.Linear(u1, u2),
            nn.ReLU(),
            nn.Linear(u2, 2) # Output 2 for regression (x, y)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x


class ConvClassRegressor(nn.Module):
    """
    An ensemble of 5 ConvSmall models, one for each class.
    Routes input to the specific model based on class index.
    """
    def __init__(self, config, num_classes=5):
        super(ConvClassRegressor, self).__init__()
        self.num_classes = num_classes

        # Create a list of sub-models
        # We use ModuleList so PyTorch registers parameters correctly
        self.models = nn.ModuleList([ConvSmall(config) for _ in range(num_classes)])

    def forward(self, x, class_indices):
        """
        Args:
            x: Input images (B, 3, H, W)
            class_indices: Class indices (B,)
        Returns:
            outputs: Predictions (B, 2)
        """
        batch_size = x.size(0)
        outputs = torch.zeros(batch_size, 2, device=x.device)

        # Process each class present in the batch
        unique_classes = torch.unique(class_indices)

        for cls_idx in unique_classes:
            # Create mask for this class
            mask = (class_indices == cls_idx)

            # Select inputs for this class
            class_inputs = x[mask]

            # Forward pass through the specific sub-model
            class_outputs = self.models[cls_idx](class_inputs)

            # Scatter results back to the main output tensor
            outputs[mask] = class_outputs

        return outputs

    def summarize(self):
        """
        Prints a summary of ONE sub-model (since they are identical)
        and the total parameters of the ensemble.
        """
        print(f"\n{'='*40}")
        print(f"ENSEMBLE SUMMARY ({self.num_classes} sub-models)")
        print(f"{'='*40}")

        # Summarize just the first model to keep it clean
        single_model_params = 0
        print("Architecture of Single Sub-Model:")
        for name, param in self.models[0].named_parameters():
            if param.requires_grad:
                single_model_params += param.numel()

        print(f"  Params per Sub-Model: {single_model_params:,}")

        total_params = single_model_params * self.num_classes
        print(f"{'TOTAL TRAINABLE (All 5)':<25} | {total_params:<15,}")
        print(f"{'='*40}\n")
        return total_params
