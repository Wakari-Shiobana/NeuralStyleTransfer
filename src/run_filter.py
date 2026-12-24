from pathlib import Path

from configs.filter_config import FILTER_CONFIG
from src.utils.image_filter import image_filter, save_image_paths

def run_filter():
    image_paths = sorted([path for path in FILTER_CONFIG["content_dir"].rglob("*") if path.is_file() and path.suffix.lower() in FILTER_CONFIG["extensions"]])
    image_paths, oversized_count, invalid_count = image_filter(image_paths, FILTER_CONFIG["max_pixels"], FILTER_CONFIG["max_count"])

    print("Content image filter completed.")
    print("Oversized image count:", oversized_count)
    print("Invalid image count:", invalid_count)
    print("Selected image count:", len(image_paths))

    content_filter_path = FILTER_CONFIG["filter_dir"] / FILTER_CONFIG["content_filter_name"]
    save_image_paths(image_paths, content_filter_path)
    print(f"Content image paths saved to {content_filter_path}.")

    image_paths = sorted([path for path in FILTER_CONFIG["style_dir"].rglob("*") if path.is_file() and path.suffix.lower() in FILTER_CONFIG["extensions"]])
    image_paths, oversized_count, invalid_count = image_filter(image_paths, FILTER_CONFIG["max_pixels"], FILTER_CONFIG["max_count"])

    print("Style image filter completed.")
    print("Oversized image count:", oversized_count)
    print("Invalid image count:", invalid_count)
    print("Selected image count:", len(image_paths))

    style_filter_path = FILTER_CONFIG["filter_dir"] / FILTER_CONFIG["style_filter_name"]
    save_image_paths(image_paths, style_filter_path)
    print(f"Style image paths saved to {style_filter_path}.")

if __name__ == "__main__":
    run_filter()