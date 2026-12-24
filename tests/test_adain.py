import torch

from src.operations.adain import adaptive_instance_normalization

def test_adain():
    content_image = torch.rand(1, 512, 32, 32, requires_grad=True)
    style_image = torch.rand(1, 512, 64, 64, requires_grad=True)

    output = adaptive_instance_normalization(content_image, style_image)

    assert output.shape == content_image.shape

    output_mean = output.mean(dim=(2, 3))
    style_mean = style_image.mean(dim=(2, 3))

    assert torch.allclose(output_mean, style_mean, atol=1e-5)

    output_std = output.std(dim=(2, 3), unbiased=False)
    style_std = style_image.std(dim=(2, 3), unbiased=False)

    assert torch.allclose(output_std, style_std, atol=1e-4)

    loss = output.mean()
    loss.backward()

    assert content_image.grad is not None
    assert style_image.grad is not None

    print("AdaIN test passed.")

if __name__ == "__main__":
    test_adain()