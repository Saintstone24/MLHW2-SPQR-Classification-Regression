import json
import torch

def load_config(config_path="config.json"):
    """Load configuration from JSON file, filling machine-specific paths from src/local_paths.py"""
    from src.local_paths import ANNOTATIONS_FILE, IMG_DIR, RAY_STORAGE_PATH

    with open(config_path, 'r') as f:
        config = json.load(f)

    if "paths" in config:
        config["paths"].setdefault("annotations_file", ANNOTATIONS_FILE)
        config["paths"].setdefault("img_dir", IMG_DIR)
    if "ray" in config:
        config["ray"].setdefault("storage_path", RAY_STORAGE_PATH)

    return config

def load_device():
    if(torch.cuda.is_available()):
        return "cuda"
    else:
        return "cpu"

def add_config_to_plot(fig, config):

    info = []  # Start with empty list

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

    # Only add text if we have any info
    if info:
        fig.text(0.98, 0.98, '\n'.join(info),
                 transform=fig.transFigure,
                 fontsize=9,
                 verticalalignment='top',
                 horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
