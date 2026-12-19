import torch
import matplotlib.pyplot as plt
from pathlib import Path

def tensor_to_image(image: torch.Tensor):
    image = image.detach().cpu()

    if image.ndim == 4:
        image = image.squeeze(0)
    
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Expect image shape [3, H, W] or [1, 3, H, W].")
    
    image = image.permute(1, 2, 0)

    return image.numpy()

def show_image(image: torch.Tensor, title: str | None = None) -> None:
    image = tensor_to_image(image)

    plt.figure(figsize=(6, 6))
    plt.imshow(image)
    if title is not None:
        plt.title(title)

    plt.axis("off")
    plt.tight_layout()
    plt.show()

def show_images(images: list[torch.Tensor], titles: list[str] | None=None) -> None:
    size = len(images)

    if size == 0:
        raise ValueError("Images must not be empty.")

    if titles is not None and len(titles) != size:
        raise ValueError("Number of titles must match number of images.")

    fig, axes = plt.subplots(1, size, figsize=(5 * size, 5.5), squeeze=False)

    for i, image in enumerate(images):
        image = tensor_to_image(image)

        axes[0, i].imshow(image)
        if titles is not None:
            axes[0, i].set_title(titles[i])

        axes[0, i].axis("off")

    plt.tight_layout()
    plt.show()

def plot_loss(loss_history: dict, title: str="Loss Curve",
log_scale: bool=False, save_path: str | None=None) -> None:
    required_keys = ["total", "content", "style"]

    for key in required_keys:
        if key not in loss_history:
            raise ValueError(f"Missing '{key}' in loss history.")

    size = len(loss_history["total"])
    if size == 0:
        raise ValueError("Loss history is empty.")

    _, axis = plt.subplots(figsize=(10, 6))

    axis.plot(range(size), loss_history["total"], label="Total Loss")
    axis.plot(range(size), loss_history["content"], label="Content Loss")
    axis.plot(range(size), loss_history["style"], label="Style Loss")

    if log_scale:
        axis.set_yscale("log")

    axis.set_xlabel("Iteration")
    axis.set_ylabel("Loss")
    axis.set_title(title)

    axis.legend()
    axis.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    
    plt.show()

def plot_learning_rate(learning_rates: list, title: str="Learning Rate Curve", save_path: str | None=None) -> None:
    size = len(learning_rates)
    if size == 0:
        raise ValueError("Learning rate history is empty.")
   
    plt.figure(figsize=(10, 5))
    plt.plot(range(size), learning_rates, label="Learning Rate")

    plt.xlabel("Iteration")
    plt.ylabel("Learning Rate")
    plt.title(title)

    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()