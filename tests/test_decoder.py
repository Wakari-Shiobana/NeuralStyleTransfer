import torch

from src.models.decoder import Decoder

def test_decoder():
    decoder = Decoder()

    features = torch.rand(1, 512, 64, 64, requires_grad=True)
    output = decoder(features)

    assert output.shape == (1, 3, 512, 512)

    print("Decoder test passed.")

if __name__ == "__main__":
    test_decoder()