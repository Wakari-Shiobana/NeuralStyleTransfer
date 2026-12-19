import torch

from src.losses.content_loss import content_loss

def test_content_loss():
    content_features = torch.rand(1, 512, 64, 64)

    loss = content_loss(content_features, content_features)

    assert torch.allclose(loss, torch.tensor(0.0))

    output_features = torch.rand_like(content_features)

    loss = content_loss(output_features, content_features)

    assert loss.ndim == 0
    assert loss.item() > 0

    print("Content loss test passed.")

if __name__ == "__main__":
    test_content_loss()