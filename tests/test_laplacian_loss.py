import torch

from src.losses.laplacian_loss import laplacian_filter, laplacian_loss

def test_laplacian_filter():
    image = torch.rand(1, 3, 512, 512)

    laplacian = laplacian_filter(image)

    assert image.shape == laplacian.shape

    print("Laplacian filter test passed.")

def test_laplacian_loss():
    output_image = torch.rand(1, 3, 512, 512)
    output_laplacian = laplacian_filter(output_image)
    loss = laplacian_loss(output_laplacian, output_laplacian)

    assert torch.allclose(loss, torch.tensor(0.0))

    content_image = torch.rand(1, 3, 512, 512)
    content_laplacian = laplacian_filter(content_image)
    loss = laplacian_loss(output_laplacian, content_laplacian)

    assert loss.item() > 0

    print("Laplacian loss test passed.")

if __name__ == "__main__":
    test_laplacian_filter()
    test_laplacian_loss()