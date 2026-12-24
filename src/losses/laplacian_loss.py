import torch
import torch.nn.functional as F

def laplacian_filter(image: torch.Tensor) -> torch.Tensor:
    kernel = torch.tensor([
        [0.0, 1.0, 0.0],
        [1.0, -4.0, 1.0],
        [0.0, 1.0, 0.0]
    ], dtype=image.dtype, device=image.device).view(1, 1, 3, 3)

    channels = image.shape[1]
    kernel = kernel.repeat(channels, 1, 1, 1)

    laplacian = F.conv2d(image, kernel, padding=1, groups=channels)

    return laplacian

def laplacian_loss(output_laplacian: torch.Tensor, content_laplacian: torch.Tensor) -> torch.Tensor:
    loss = torch.mean((output_laplacian - content_laplacian) ** 2)

    return loss