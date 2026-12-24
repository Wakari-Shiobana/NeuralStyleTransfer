import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

TRAIN_CONFIG = {
    "project_root": PROJECT_ROOT,
    "data_dir": DATA_DIR,
    "filter_dir": DATA_DIR / "filter",
    "checkpoint_dir": PROJECT_ROOT / "checkpoints",
    "content_filter_name": "content_filter.txt",
    "style_filter_name": "style_filter.txt",
    "checkpoint_name": "decoder.pth",

    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),

    "image_size": 256,

    "content_layer": "relu4_1",
    "style_layers": ["relu1_1", "relu2_1", "relu3_1", "relu4_1"],

    "batch_size": 1,
    "epochs": 20,
    "learning_rate": 1e-4,
    "content_weight": 0.1,
}