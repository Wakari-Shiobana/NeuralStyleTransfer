import torch

from src.losses.adain_loss import content_loss, style_loss

def test_content_loss():
    output_features = torch.rand(1, 512, 64, 64)
    loss = content_loss(output_features, output_features)

    assert torch.allclose(loss, torch.tensor(0.0))

    target_features = torch.rand(1, 512, 64, 64)
    loss = content_loss(output_features, target_features)

    assert loss.ndim == 0
    assert loss.item() > 0

    print("AdaIN content loss test passed.")

def test_style_loss():
    layers = ["relu1_1", "relu2_1", "relu3_1"]

    output_features = {
        "relu1_1": torch.rand(1, 64, 64, 64),
        "relu2_1": torch.rand(1, 128, 32, 32),
        "relu3_1": torch.rand(1, 256, 16, 16)
    }
    loss = style_loss(output_features, output_features, layers)

    assert torch.allclose(loss, torch.tensor(0.0))

    style_features = {layer: torch.rand_like(output_features[layer]) for layer in layers}
    loss = style_loss(output_features, style_features, layers)

    assert loss.ndim == 0
    assert loss.item() > 0

    print("AdaIN style loss test passed.")

if __name__ == "__main__":
    test_content_loss()
    test_style_loss()