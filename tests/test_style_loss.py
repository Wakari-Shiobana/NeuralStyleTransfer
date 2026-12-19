import torch

from src.losses.style_loss import gram_matrix, single_layer_style_loss, multi_layer_style_loss


def test_gram_matrix():
    
    features = torch.rand(1, 128, 64, 64)
    gram = gram_matrix(features)

    assert gram.shape == (1, 128, 128)
    assert torch.allclose(gram, gram.transpose(1, 2))
    assert torch.all(gram.diagonal(dim1=1, dim2=2) >= 0)

    print("Gram matrix test passed.")

def test_single_layer_style_loss():
    style_features = torch.rand(1, 64, 32, 32)

    loss = single_layer_style_loss(style_features, style_features)
    
    assert torch.allclose(loss, torch.tensor(0.0))

    output_features = torch.rand(1, 64, 32, 32)
    loss = single_layer_style_loss(output_features, style_features)

    assert loss.item() > 0

    print("Single-layer style loss test passed.")

def test_multi_layer_style_loss():
    layers = {
        "relu1_1",
        "relu2_1",
        "relu3_1"
    }

    output_features = {
        "relu1_1": torch.rand(1, 64, 64, 64),
        "relu2_1": torch.rand(1, 128, 32, 32),
        "relu3_1": torch.rand(1, 256, 16, 16)
    }
    style_features = {layer: torch.rand_like(output_features[layer]) for layer in layers}

    loss = multi_layer_style_loss(output_features, style_features, layers)

    assert loss.ndim == 0
    assert loss.item() > 0

    print("Multi-layer style loss test passed.")

if __name__ == "__main__":
    test_gram_matrix()
    test_single_layer_style_loss()
    test_multi_layer_style_loss()