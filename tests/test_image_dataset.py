import torch
from PIL import Image
from pathlib import Path

from src.datasets.image_dataset import ImageDataset

def test_image_dataset():
    image = Image.new("RGB", (400, 300), color="red")

    test_path = Path("results/test/test_image_dataset")
    test_path.mkdir(parents=True, exist_ok=True)

    image.save(test_path / "test_data.png")

    dataset = ImageDataset(test_path, image_size=256)

    assert len(dataset) == 1

    image_tensor = dataset[0]

    assert isinstance(image_tensor, torch.Tensor)
    assert image_tensor.shape == (3, 256, 256)
    assert image_tensor.dtype == torch.float32
    assert image_tensor.min() >= 0.0
    assert image_tensor.max() <= 1.0

    print("Image dataset test passed.")

if __name__ == "__main__":
    test_image_dataset()