import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"

CONFIG = {
    "project_root": PROJECT_ROOT,
    "assets_dir": ASSETS_DIR,
    "result_dir": PROJECT_ROOT / "results",
    "checkpoint_dir": PROJECT_ROOT / "checkpoints",
    "content_dir": ASSETS_DIR / "content",
    "style_dir": ASSETS_DIR / "style",
    "output_name" : "output.png",
    "loss_curve_name": "loss_curve.png",
    "checkpoint_name": "decoder.pth",

   "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),

    "image_size": 512,

    "content_layer": "relu4_2",
    "style_layers": ["relu1_1", "relu2_1", "relu3_1", "relu4_1", "relu5_1"],
    "adain_layer": "relu4_1",

    "content_weight": 1e-3,
    "laplacian_weight": 1.0,
    "alpha": 0.5,

    "num_steps": 1000,
    "learning_rate": 1e-2,
    "optimizer_type": "adamw",
    "use_scheduler": True,
    "weight_decay": 0.0,
    "eta_min": 1e-6,
    "log_interval": 50,

    "log_scale": True
}