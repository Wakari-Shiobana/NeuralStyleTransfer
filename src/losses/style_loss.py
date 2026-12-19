import torch

def gram_matrix(features: torch.Tensor) -> torch.Tensor:
    batch_size, channels, height, width = features.shape

    features = features.view(batch_size, channels, height * width)

    gram = torch.bmm(features, features.transpose(1, 2))

    return gram

def single_layer_style_loss(output_features: torch.Tensor, style_features: torch.Tensor) -> torch.Tensor:
    _, channels, height, width = output_features.shape

    output_gram = gram_matrix(output_features)
    style_gram = gram_matrix(style_features)

    loss =  torch.mean((output_gram - style_gram) ** 2) / (4.0 * (channels * height * width) ** 2)

    return loss

def multi_layer_style_loss(output_features, style_features, layers, weights=None) -> torch.Tensor:
    if weights is None:
        weights = {layer: 1.0 / len(layers) for layer in layers}

    total_loss = 0.0

    for layer in layers:
        layer_loss = single_layer_style_loss(output_features[layer], style_features[layer])
        total_loss += weights[layer] * layer_loss

    return total_loss