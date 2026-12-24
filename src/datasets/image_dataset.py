from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.utils.image_filter import load_image_paths

class ImageDataset(Dataset):
    def __init__(self, cache_path: Path, image_size: int=256):
        if not cache_path.is_file():
            raise FileExistsError("Missing image filter.")

        self.image_paths = load_image_paths(cache_path)

        self.transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image = self.transform(image)
        except Exception as error:
            raise RuntimeError(f"Failed to load image: {image_path}.") from error

        return image