import matplotlib.pyplot as plt

def generate_description(config):
    # Build config text
    info = []
    # Check and add each parameter if it exists
    if config.get('model') and 'name' in config['model']:
        info.append(config['model']['name'])

    if config.get('training') and 'criterion' in config['training']:
        info.append(f"LOSS: {config['training']['criterion']}")

    if config.get('training') and 'optimizer' in config['training']:
        optimizer = config['training']['optimizer']
        info.append(f"Optim: {optimizer}")
        if optimizer == "SDG" and 'weight_decay' in config['training']:
            info.append(f"Mom: {config['training']['momentum']}")

    if config.get('training') and 'learning_rate' in config['training']:
        info.append(f"LR: {config['training']['learning_rate']:.1e}")

    if config.get('training') and 'weight_decay' in config['training']:
        info.append(f"WD: {config['training']['weight_decay']:.1e}")

    if config.get('data') and 'batch_size' in config['data']:
        info.append(f"BS: {config['data']['batch_size']}")

    return info


def complete_classifier_plot(train_losses, val_losses, val_accuracies,
                            val_class_accuracies, class_id_to_name,
                            test_class_accuracies, config, figsize=(14, 10)):
    """
    AI generated summary
    Create a comprehensive visualization of classifier training results.

    This function generates a 4-panel figure showing:
    1. Training and validation loss curves
    2. Overall and per-class validation accuracies over epochs
    3. Final per-class test accuracies as a bar chart
    4. Configuration information

    Args:
        train_losses (list): List of training losses per epoch
        val_losses (list): List of validation losses per epoch
        val_accuracies (list): List of overall validation accuracies per epoch
        val_class_accuracies (list): List of lists containing per-class validation
                                    accuracies per epoch
        class_id_to_name (dict): Dictionary mapping class IDs to class names
        test_class_accuracies (dict): Dictionary mapping class names to final
                                     test accuracies
        config (dict): Training configuration dictionary
        figsize (tuple): Figure size (width, height) in inches

    Returns:
        matplotlib.figure.Figure: The generated figure object
    """
    # Create figure with grid layout
    fig = plt.figure(figsize=figsize)
    grid_spec = fig.add_gridspec(4, 1, height_ratios=[3, 3, 3, 1], hspace=1)

    # Define distinct colors for each class (extend if needed)
    CLASS_COLORS = ['#61a0af', '#d64045', '#253031', '#679436', '#b88b4a']

    # ========== PANEL 1: LOSS CURVES ==========
    loss_ax = fig.add_subplot(grid_spec[0])
    epochs_range = range(1, len(train_losses) + 1)

    # Plot training and validation loss
    loss_ax.plot(epochs_range, train_losses, label='Train Loss',
                 linewidth=2, color="#00bfff")
    loss_ax.plot(epochs_range, val_losses, label='Val Loss',
                 linewidth=2, color="#ff0800")

    loss_ax.set_ylabel('Loss', fontsize=12)
    loss_ax.legend(fontsize=11)
    loss_ax.grid(True, alpha=0.3)
    loss_ax.set_title('Training and Validation Loss',
                     fontsize=12, fontweight='bold', pad=10)

    # ========== PANEL 2: ACCURACY CURVES ==========
    accuracy_ax = fig.add_subplot(grid_spec[1])
    epochs_range = range(1, len(val_accuracies) + 1)
    num_classes = len(class_id_to_name)

    # Plot overall validation accuracy (thick black line)
    accuracy_ax.plot(epochs_range, val_accuracies, 'k-',
                     label='Overall Accuracy', linewidth=3, alpha=0.9)

    # Plot per-class validation accuracies
    for class_idx in range(num_classes):
        # Extract accuracy for this class across all epochs
        class_accuracies = [epoch_acc[class_idx] for epoch_acc in val_class_accuracies]
        color = CLASS_COLORS[class_idx % len(CLASS_COLORS)]
        class_name = class_id_to_name[class_idx]

        accuracy_ax.plot(epochs_range, class_accuracies, '--',
                        label=f'Class {class_name}', color=color,
                        linewidth=1.5, alpha=0.7)

    accuracy_ax.set_xlabel('Epoch', fontsize=12)
    accuracy_ax.set_ylabel('Accuracy (%)', fontsize=12)

    # Adjust legend based on number of classes
    if val_class_accuracies and len(val_class_accuracies[0]) > 3:
        accuracy_ax.legend(fontsize=9, ncol=3, loc='upper left')
    else:
        accuracy_ax.legend(fontsize=10)

    accuracy_ax.grid(True, alpha=0.3)
    accuracy_ax.set_title('Validation Accuracy (Overall + Per-Class)',
                         fontsize=12, fontweight='bold', pad=10)

    # ========== PANEL 3: FINAL TEST ACCURACIES ==========
    bar_ax = fig.add_subplot(grid_spec[2])

    if test_class_accuracies and len(test_class_accuracies) > 0:
        # Prepare data for bar chart
        class_names = list(test_class_accuracies.keys())
        accuracy_values = list(test_class_accuracies.values())

        # Create bar chart
        bars = bar_ax.bar(class_names, accuracy_values, alpha=0.7,
                         edgecolor='black', width=0.6)

        # Color bars using class colors
        for bar_idx, bar in enumerate(bars):
            color_idx = bar_idx % len(CLASS_COLORS)
            bar.set_color(CLASS_COLORS[color_idx])

            # Add accuracy labels on top of bars
            accuracy = accuracy_values[bar_idx]
            bar_ax.text(bar.get_x() + bar.get_width() / 2,
                       bar.get_height() + 1, f'{accuracy:.1f}%',
                       ha='center', va='bottom', fontsize=9)

        # Set appropriate y-axis limits
        max_accuracy = max(accuracy_values) if accuracy_values else 100
        bar_ax.set_ylim(0, min(100, max_accuracy * 1.15))

        bar_ax.set_xlabel('Class', fontsize=12)
        bar_ax.set_ylabel('Final Accuracy (%)', fontsize=12)
        bar_ax.set_xticks(class_names)
        bar_ax.set_xticklabels(class_names)
        bar_ax.set_title('Per-Class Test Accuracy',
                        fontsize=12, fontweight='bold', pad=10)
        bar_ax.grid(True, alpha=0.3, axis='y')

    # ========== PANEL 4: CONFIGURATION INFO ==========
    config_ax = fig.add_subplot(grid_spec[3])
    config_ax.axis('off')

    # Generate and display configuration text
    info_lines = generate_description(config)
    if info_lines:
        config_text = "  |  ".join(info_lines)
        config_ax.text(0.5, 0.5, config_text,
                      horizontalalignment='center',
                      verticalalignment='center',
                      fontsize=11,
                      transform=config_ax.transAxes,
                      bbox=dict(boxstyle='round', facecolor='whitesmoke', alpha=0.9))

    return fig
