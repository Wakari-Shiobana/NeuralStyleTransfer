import torch
from torch.utils.data import DataLoader

from configs.train_config import TRAIN_CONFIG
from src.training.train_decoder import train_decoder
from src.datasets.image_dataset import ImageDataset

def run_training():
    print("Using device:", TRAIN_CONFIG["device"])

    content_filter_path = TRAIN_CONFIG["filter_dir"] / TRAIN_CONFIG["content_filter_name"]
    content_dataset = ImageDataset(content_filter_path, TRAIN_CONFIG["image_size"])
    print(f"Load content image paths from {content_filter_path}.")
    if len(content_dataset) == 0:
        raise RuntimeError("Content dataset is empty.")

    style_filter_path = TRAIN_CONFIG["filter_dir"] / TRAIN_CONFIG["style_filter_name"]
    style_dataset = ImageDataset(style_filter_path, TRAIN_CONFIG["image_size"])
    print(f"Load style image paths from {style_filter_path}.")
    if len(style_dataset) == 0:
        raise RuntimeError("Style dataset is empty.")

    content_loader = DataLoader(
        content_dataset,
        batch_size=TRAIN_CONFIG["batch_size"],
        shuffle=True,
        num_workers=0,
        drop_last=True,
        pin_memory=(TRAIN_CONFIG["device"] == torch.device("cuda"))
    )
    style_loader = DataLoader(
        style_dataset,
        batch_size=TRAIN_CONFIG["batch_size"],
        shuffle=True,
        num_workers=0,
        drop_last=True,
        pin_memory=(TRAIN_CONFIG["device"] == torch.device("cuda"))
    )

    if len(content_loader) == 0 or len(style_loader) == 0:
        raise RuntimeError("Not enough images to create a complete batch.")

    checkpoint_path = TRAIN_CONFIG["checkpoint_dir"] / TRAIN_CONFIG["checkpoint_name"]
    train_decoder(
        content_loader=content_loader,
        style_loader=style_loader,
        content_layer=TRAIN_CONFIG["content_layer"],
        style_layers=TRAIN_CONFIG["style_layers"],
        epochs=TRAIN_CONFIG["epochs"],
        learning_rate=TRAIN_CONFIG["learning_rate"],
        content_weight=TRAIN_CONFIG["content_weight"],
        device=TRAIN_CONFIG["device"],
        save_path = checkpoint_path
    )
    print(f"Checkpoint saved to {checkpoint_path}.")

if __name__ == "__main__":
    run_training()