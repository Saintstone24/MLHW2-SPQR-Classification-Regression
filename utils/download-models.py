import torch
from torchvision import models
import os
import urllib.request
import urllib.parse
import ssl

# ==========================================
# CONFIGURATION
# ==========================================
SAVE_DIR = "my_offline_models"

MODEL_ROSTER = {
    'resnet18': (models.resnet18, models.ResNet18_Weights.DEFAULT),
    'resnet50': (models.resnet50, models.ResNet50_Weights.DEFAULT),
    'densenet121': (models.densenet121, models.DenseNet121_Weights.DEFAULT),

    # "efficientnet2" usually refers to V2 Small, Medium, or Large.
    # Using Small (S) as a good default for laptops.
    'efficientnet2': (models.efficientnet_v2_m, models.EfficientNet_V2_M_Weights.DEFAULT),

    # "mobilenet3" usually refers to V3 Large or Small. Using Large.
    'mobilenet3': (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT),
}

# TELEGRAM CONFIG
# Insert your details here
TELEGRAM_BOT_TOKEN = ""
TELEGRAM_CHAT_ID = ""

def send_telegram_msg(message):
    """
    Sends a notification to Telegram using standard libraries (no extra pip install).
    """
    if TELEGRAM_BOT_TOKEN == "":
        print("-> [Info] Telegram token not set. Skipping notification.")
        return

    base_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    params = urllib.parse.urlencode({'chat_id': TELEGRAM_CHAT_ID, 'text': message})
    url = f"{base_url}?{params}"

    try:
        # Create an unverified context to avoid SSL certificate errors on some machines
        context = ssl._create_unverified_context()
        with urllib.request.urlopen(url, context=context) as response:
            if response.getcode() == 200:
                print("-> [Telegram] Notification sent.")
    except Exception as e:
        print(f"-> [Telegram] Failed to send: {e}")

def download_selected_models(model_list):
    """
    Iterates through the list, checks for existence, downloads, and notifies.
    """

    send_telegram_msg("[MODEL DOWNLOADER HOMEWORK 2] STARTING MODEL DOWNLOAD")

    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)
        print(f"Created directory: {SAVE_DIR}")

    print(f"Processing list: {model_list}\n")

    for model_name in model_list:
        if model_name not in MODEL_ROSTER:
            print(f"[Skipped] '{model_name}' is not defined in MODEL_ROSTER map.")
            continue

        filename = f"{model_name}_weights.pth"
        save_path = os.path.join(SAVE_DIR, filename)

        # 1. Check if exists
        if os.path.exists(save_path):
            print(f"[Exists] {model_name} found at {save_path}. Skipping download.")
            continue

        # 2. Download
        print(f"[Downloading] {model_name}...")
        try:
            model_builder, model_weights = MODEL_ROSTER[model_name]

            model = model_builder(weights=model_weights)
            # Save the state_dict
            torch.save(model.state_dict(), save_path)

            msg = f"Model Downloaded: {model_name}\nSaved to: {filename}"
            print(msg)
            send_telegram_msg(msg)

        except Exception as e:
            err_msg = f"Failed to download {model_name}: {str(e)}"
            print(err_msg)
            send_telegram_msg(err_msg)


    send_telegram_msg("[MODEL DOWNLOADER HOMEWORK 2] CLOSING MODEL DOWNLOAD")
    print("\nAll tasks completed.")

if __name__ == "__main__":
    # The list of models you want to download
    my_models_to_download = [
        'resnet18',
        'resnet50',
        'densenet121',
        'efficientnet2',
        'mobilenet3'
    ]

    # --- RUN DOWNLOADER ---
    download_selected_models(my_models_to_download)
