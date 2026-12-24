import torch
from torchvision import transforms
from pathlib import Path
from PIL import Image

def load_image(image_path: Path, image_size: int | None=None, center_crop: bool=False, device: torch.device="cuda") -> torch.Tensor:
    if not image_path.is_file():
        raise FileExistsError(f"Image not fount: {image_path}")

    if image_size is not None and image_size <= 0:
        raise ValueError("Image size must be positive.")

    transform_list = []
    if image_size is not None:
        transform_list.append(transforms.Resize(image_size))
        if center_crop:
            transform_list.append(transforms.CenterCrop(image_size))
    transform_list.append(transforms.ToTensor())
    transform = transforms.Compose(transform_list)

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = transform(image)

    image = image.unsqueeze(0).to(device)

    return image

def save_image(image: torch.Tensor, save_path: Path) -> None:
    if image.ndim == 4:
        if image.shape[0] != 1:
            raise ValueError("Expected a batch size of 1.")
        image = image.squeeze(0)

    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Expected image shape [3, H, W] or [1, 3, H, W].")

    image = image.detach().cpu()
    image = image.clamp(0.0, 1.0)
    image = image.permute(1, 2, 0).contiguous()
    image = (image.numpy() * 255).round().astype("uint8")

    pil_image = Image.fromarray(image)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    pil_image.save(save_path)