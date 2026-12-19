import torch
import torch.nn as nn
from torchvision.models import vgg19, VGG19_Weights

class VGG19FeatureExtractor(nn.Module):
    # Indices of each ReLU layer in VGG19.features
    LAYER_MAP = {
        "relu1_1": 1,
        "relu2_1": 6,
        "relu3_1": 11,
        "relu4_1": 20,
        "relu4_2": 22,
        "relu5_1": 29
    }

    def __init__(self):
        super(VGG19FeatureExtractor, self).__init__()

        weights = VGG19_Weights.DEFAULT
        vgg = vgg19(weights=weights)

        self.features = vgg.features

        # Freeze vgg parameters
        for param in self.features.parameters():
            param.requires_grad_(False)

        # Normalization statistics
        preprocess = weights.transforms()

        self.register_buffer("mean", torch.tensor(preprocess.mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(preprocess.std).view(1, 3, 1, 1))

        self.eval()

    def forward(self, image, layers=None):
        if layers is None:
            layers = list(self.LAYER_MAP.keys())

        x = (image - self.mean) / self.std
        outputs = {}
        max_index = max(self.LAYER_MAP[name] for name in layers)

        for index, layer in enumerate(self.features):
            x = layer(x)

            for name in layers:
                if index == self.LAYER_MAP[name]:
                    outputs[name] = x

            if index >= max_index:
                break

        return outputs