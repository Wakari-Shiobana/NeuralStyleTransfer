import torch
import torch.nn.functional as F
from pathlib import Path

from src.operations.adain import adaptive_instance_normalization

class AdaINStyleTransfer:
    def __init__(self, encoder, decoder, checkpoint_path: Path="checkpoints/decoder.pth", device: torch.device | None=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.encoder = encoder
        self.encoder.eval()

        for param in self.encoder.parameters():
            param.requires_grad_(False)

        self.decoder = decoder

        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Decoder checkpoint not found: {checkpoint_path}.")

        state_dict = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.decoder.load_state_dict(state_dict)
        self.decoder.eval()

    @staticmethod
    def pad_to_multiple(image: torch.Tensor, multiple: int=8) -> torch.Tensor:
        height, width = image.shape[-2:]

        pad_height = (-height) % multiple
        pad_width = (-width) % multiple

        if pad_height == 0 or pad_width == 0:
            return image

        return F.pad(image, (0, pad_width, 0, pad_height), mode="replicate")

    @torch.inference_mode
    def stylize(self, content_image: torch.Tensor, style_image: torch.Tensor, layer, alpha: float=1.0) -> torch.Tensor:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("Invalid alpha value.")

        if min(content_image.shape[-2:]) < 32 or min(style_image.shape[-2:]) < 32:
            raise ValueError("Images must be at least 32 * 32.")
        
        original_height, original_width = content_image.shape[-2:]
        padded_content = self.pad_to_multiple(content_image)

        content_features = self.encoder(padded_content, [layer])[layer]
        style_features = self.encoder(style_image, [layer])[layer]

        target_features = adaptive_instance_normalization(content_features, style_features)
        target_features = (alpha * target_features + (1.0 - alpha) * content_features)

        output_image = self.decoder(target_features)
        output_image = output_image[:, :, :original_height, :original_width]
        output_image = output_image.clamp(0.0, 1.0)

        return output_image