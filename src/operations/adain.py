import torch

def adaptive_instance_normalization(content_features: torch.Tensor, style_features: torch.Tensor, eps: float=1e-6) -> torch.Tensor:
    content_mean = content_features.mean(dim=(2, 3), keepdim=True)
    content_std = content_features.std(dim=(2, 3), keepdim=True, unbiased=False)

    style_mean = style_features.mean(dim=(2, 3), keepdim=True)
    style_std = style_features.std(dim=(2, 3), keepdim=True, unbiased=False)

    normalized_content = (content_features - content_mean) / (content_std + eps)

    output = normalized_content * style_std + style_mean

    return output