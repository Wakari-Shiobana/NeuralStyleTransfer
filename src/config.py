import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
RESULTS_DIR = PROJECT_ROOT / "results"
CONTENT_DIR = ASSETS_DIR / "content"
STYLE_DIR = ASSETS_DIR / "style"
OUTPUT_NAME = "output.png"
LOSS_CURVE_NAME = "loss_curve.png"
LEARNING_RATE_CURVE_NAME = "learning_rate_curve.png"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 512

CONTENT_LAYER = "relu4_2"
STYLE_LAYERS = ["relu1_1", "relu2_1", "relu3_1", "relu4_1", "relu5_1"]
CONTENT_WEIGHT = 1.0
STYLE_WEIGHT = 1e4

NUM_STEPS = 500
LEARNING_RATE = 1e-4
OPTIMIZER_TYPE = "adamw"
USE_SCHEDULER = True
WEIGHT_DECAY = 0.0
ETA_MIN = 1e-6
LOG_INTERVAL = 50

LOG_SCALE = True