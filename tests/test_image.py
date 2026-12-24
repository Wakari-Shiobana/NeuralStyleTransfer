import torch
from pathlib import Path

from src.utils.image import load_image, save_image

def test_load_image():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image = load_image(Path("assets/content/city.jpg"), image_size=512, center_crop=True, device=device)

    print("Shape:", image.shape)
    print("Device:", image.device)
    print("Min:", image.min().item())
    print("Max:", image.max().item())

    assert image.shape == (1, 3, 512, 512)
    assert image.device.type == device.type
    assert image.min() >= 0.0
    assert image.max() <= 1.0

    print("Image loading test passed.")

def test_save_image():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image = torch.rand(1, 3, 512, 512, device=device)
    save_path = Path("results/test/test_image")
    save_path.mkdir(parents=True, exist_ok=True)

    image_path = save_path / "image.png"

    save_image(image, image_path)

    assert image_path.is_file()

    loaded_image = load_image(image_path)
    assert loaded_image.shape == (1, 3, 512, 512)

    print("Image saving test passed.")

if __name__ == "__main__":
    test_load_image()
    test_save_image()