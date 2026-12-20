import torch

def content_loss(output_features: torch.Tensor, content_features: torch.Tensor) -> torch.Tensor:
    loss = 0.5 * torch.mean((output_features - content_features) ** 2)

    return loss