import warnings
from pathlib import Path
from PIL import Image
from tqdm import tqdm

def image_filter(image_paths: list[Path], max_pixels: int | None=None, max_count: int | None=None) -> list[Path]:
    valid_paths = []
    oversized_count = 0
    invalid_count = 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)

        for path in tqdm(image_paths, desc="Filtering image", unit="image", leave=False):
            try:
                with Image.open(path) as image:
                    if max_pixels is not None:
                        width, height = image.size
                        if width * height > max_pixels:
                            oversized_count += 1
                            continue

                    image.verify()

                with Image.open(path) as image:
                    image.load()

                valid_paths.append(path)

                if len(valid_paths) >= max_count:
                    break

            except Exception:
                invalid_count += 1

    return valid_paths, oversized_count, invalid_count

def save_image_paths(image_path: list[Path], save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with save_path.open("w", encoding="utf-8") as file:
        for path in image_path:
            file.write(f"{path.resolve()}\n")

    print(f"Image paths saved to {save_path}.")

def load_image_paths(load_path: Path) -> list[Path]:
    with load_path.open("r", encoding="utf-8") as file:
        paths = [Path(line.strip()) for line in file if line.strip()]

    print(f"Load image paths from {load_path}.")

    return paths