from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

FILTER_CONFIG = {
    "project_root": PROJECT_ROOT,
    "data_dir": DATA_DIR,
    "content_dir": DATA_DIR / "content",
    "style_dir": DATA_DIR / "style",
    "filter_dir": DATA_DIR / "filter",
    "content_filter_name": "content_filter.txt",
    "style_filter_name": "style_filter.txt",

    "extensions": {".jpg", ".jpeg", ".png", ".webg"},

    "max_pixels": 1e6,
    "max_count": 1e4
}