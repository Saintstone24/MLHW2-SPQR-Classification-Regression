import torch
import torch.nn as nn
import numpy as np

class ConvRegressor(nn.Module):
    def __init__(self, config):
        """
        A modular Convolutional Regressor optimized via Ray Tune.

        Expected config keys:
        - c: Base channel count
        - k1: Kernel size for block 1 & 2
        - k3: Kernel size for block 3 & 4 ("same" or "lower")
        - k5: Kernel size for block 5 ("same" or "lower")
        - f1, f2: Reduction factors for fully connected layers
        """
        super(ConvRegressor, self).__init__()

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
        # Helper to keep code minimal
        def conv_block(in_c, out_c, k):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=k, padding=padding),
                nn.BatchNorm2d(out_c),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)
            )

        # 5 Convolutional Layers
        # Channels grow geometrically: c -> 2c -> 4c -> 8c -> 16c
        self.features = nn.Sequential(
            conv_block(3, c, k1),         # Conv1
            conv_block(c, c*2, k1),       # Conv2 (uses k1)
            conv_block(c*2, c*4, k3),     # Conv3
            conv_block(c*4, c*8, k3),     # Conv4 (uses k3)
            conv_block(c*8, c*16, k5)     # Conv5
        )

        # Regression Head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Units calculation
        # Output of conv features is 16*c channels
        input_units = c * 16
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

    def summarize(self):
        """
        Prints a simple model summary and returns the number of trainable parameters.
        """
        print(f"\n{'='*40}")
        print(f"{'Layer':<20} | {'Parameters':<15}")
        print(f"{'='*40}")

        total_params = 0
        for name, param in self.named_parameters():
            if param.requires_grad:
                num_params = param.numel()
                total_params += num_params
                # Print layer-wise (grouped by module name for brevity)
                # Just printing the first part of the name to keep it clean
                # e.g., features.0.0.weight -> features.0.0
                short_name = ".".join(name.split(".")[:3])
                # print(f"{short_name:<20} | {num_params:<15}")

        print(f"{'TOTAL TRAINABLE':<20} | {total_params:<15}")
        print(f"{'='*40}\n")
        return total_params
