"""
AI GENERATED
PRINTS THE STATS OF SOME MODELS GIVEN IN THE MAIN
USED FOR LAYER ANALYSIS AND MODEL COMPARAISON
PRELIMINARY STUDY FOR TRANSFER LEARNING
"""
import torch
import torch.nn as nn
from torchvision import models

def print_detailed_stats(model):
    """
    Prints detailed information about leaf layers, input/output sizes, and parameter counts.
    """
    print(f"\n{'-'*105}")
    print(f"{'Layer Name':<45} | {'Type':<15} | {'In':<10} | {'Out':<10} | {'Params':<10}")
    print(f"{'-'*105}")

    total_params = 0
    layer_count = 0

    # model.named_modules() recursively returns every module.
    # We iterate and skip containers (layers that have children) to focus on atomic layers (Conv, Linear, BN).
    for name, layer in model.named_modules():

        # If a layer has children, it's a container (like Sequential, Bottleneck, or the Model itself).
        # We skip these to avoid double-counting parameters or printing wrapper blocks.
        if len(list(layer.children())) > 0:
            continue

        layer_count += 1
        type_name = layer.__class__.__name__

        # Determine Input/Output shapes based on layer type
        in_val = "-"
        out_val = "-"

        if isinstance(layer, nn.Conv2d):
            in_val = layer.in_channels
            out_val = layer.out_channels
        elif isinstance(layer, nn.Linear):
            in_val = layer.in_features
            out_val = layer.out_features
        elif isinstance(layer, (nn.BatchNorm2d, nn.BatchNorm1d)):
            in_val = layer.num_features
            out_val = layer.num_features

        # Count parameters for this specific layer (weights + bias)
        # recurse=False ensures we don't count sub-module parameters if we messed up the children check
        params = sum(p.numel() for p in layer.parameters(recurse=False))
        total_params += params

        # Print the row
        print(f"{name:<45} | {type_name:<15} | {str(in_val):<10} | {str(out_val):<10} | {params:<10}")

    print(f"{'-'*105}")
    print(f"Total Leaf Layers: {layer_count}")
    print(f"Total Parameters:  {total_params:,}")
    print(f"{'-'*105}")

def inspect_model(model_name, model_fn):
    print(f"\n\n{'='*30} Inspecting {model_name} {'='*30}")

    # 1. Load the model
    try:
        model = model_fn(weights=None)
    except:
        model = model_fn(pretrained=False)

    # 2. Print Detailed Stats (The new feature)
    # Note: For huge models like DenseNet/ResNet152, this list will be very long.
    print_detailed_stats(model)

    # 3. Heuristics to find the last layer
    last_layer_name = None
    last_layer_attr = None

    if hasattr(model, 'fc'):
        last_layer_name = 'fc'
        last_layer_attr = model.fc
    elif hasattr(model, 'classifier'):
        last_layer_name = 'classifier'
        last_layer_attr = model.classifier
    elif hasattr(model, 'heads'):
        last_layer_name = 'heads'
        last_layer_attr = model.heads
    else:
        print("\n[!] Could not automatically detect standard layer name (fc/classifier).")
        return

    print(f"\n[Head Analysis]")
    print(f"-> Last Layer Name: model.{last_layer_name}")

    in_features = 0
    if isinstance(last_layer_attr, nn.Linear):
        in_features = last_layer_attr.in_features
    elif isinstance(last_layer_attr, nn.Sequential):
        # Find the last Linear layer in the sequential block
        for layer in reversed(last_layer_attr):
            if isinstance(layer, nn.Linear):
                in_features = layer.in_features
                break

    print(f"-> Input Features (in_features): {in_features}")

    # 4. Verify Input Size
    test_sizes = [224, 299]
    input_size_found = False
    model.eval()

    for size in test_sizes:
        try:
            dummy_input = torch.randn(1, 3, size, size)
            _ = model(dummy_input)
            print(f"-> Input Test: Success with image size {size}x{size}")
            input_size_found = True
            break
        except Exception:
            pass

    if not input_size_found:
        print("-> Input Test: Standard sizes (224, 299) might have issues.")

def main():
    # A list of the models you are interested in
    model_inventory = [
        ("ResNet18", models.resnet18),
        ("DenseNet121", models.densenet121),
        ("MobileNet V2", models.mobilenet_v2),
        ("EfficientNet B0", models.efficientnet_b0),
        ("AlexNet", models.alexnet)
    ]

    for name, fn in model_inventory:
        inspect_model(name, fn)

if __name__ == "__main__":
    main()
