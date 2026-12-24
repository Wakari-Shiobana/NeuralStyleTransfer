import torch

def content_loss(output_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
    return torch.mean((output_features - target_features) ** 2)

def style_loss(output_features, style_features, layers) -> torch.Tensor:
    loss = 0.0

    for layer in layers:
        output_mean = output_features[layer].mean(dim=(2, 3), keepdim=True)
        output_std = output_features[layer].std(dim=(2, 3), keepdim=True, unbiased=False)

        style_mean = style_features[layer].mean(dim=(2, 3), keepdim=True)
        style_std = style_features[layer].std(dim=(2, 3), keepdim=True, unbiased=False)

        loss += torch.mean((output_mean - style_mean) ** 2)
        loss += torch.mean((output_std - style_std) ** 2)

    return loss