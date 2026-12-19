import torch

from src.utils.visualization import show_image, show_images

def test_show_image():
    image = torch.rand(1, 3, 512, 512)

    show_image(image, title="Random Image")

def test_show_images():
    images = {
        torch.rand(1, 3, 512, 512),
        torch.rand(1, 3, 512, 512),
        torch.rand(1, 3, 512, 512)
    }
    titles = ["Image 1", "Image 2", "Image 3"]

    show_images(images, titles)

if __name__ == "__main__":
    test_show_image()
    test_show_images()