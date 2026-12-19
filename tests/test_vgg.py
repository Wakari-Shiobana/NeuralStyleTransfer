import torch

from src.models.vgg import VGG19FeatureExtractor

def test_vgg():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    extractor = VGG19FeatureExtractor().to(device)
    image = torch.rand(1, 3, 512, 512).to(device)

    with torch.no_grad():
        features = extractor(image)

    for name, feature in features.items():
        print(name, feature.shape)

if __name__ == "__main__":
    test_vgg()