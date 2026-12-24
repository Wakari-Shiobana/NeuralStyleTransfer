import torch
from itertools import cycle
from pathlib import Path
from tqdm import tqdm

from src.models.vgg import VGG19FeatureExtractor
from src.models.decoder import Decoder
from src.losses.adain_loss import content_loss, style_loss
from src.operations.adain import adaptive_instance_normalization

def train_decoder(content_loader, style_loader, content_layer, style_layers, epochs: int=20, learning_rate: float=1e-4, content_weight: float=0.1, device: torch.device="cuda", save_path: Path | None=None):
    if content_layer not in style_layers:
        raise ValueError(f"{content_layer} must be included in style_layers.")
    
    encoder = VGG19FeatureExtractor().to(device)
    decoder = Decoder().to(device)

    encoder.eval()
    decoder.train()

    for param in encoder.parameters():
        param.requires_grad_(False)

    optimizer = torch.optim.AdamW(decoder.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        total_loss = 0.0

        for content_image, style_image in tqdm(zip(content_loader, cycle(style_loader)), total=len(content_loader), desc=f"Epoch [{epoch + 1}/{epochs}]", unit="batch", leave=False):
            content_image = content_image.to(device)
            style_image = style_image.to(device)

            with torch.no_grad():
                content_features = encoder(content_image, [content_layer])[content_layer]
                style_features = encoder(style_image, style_layers)

                target_features = adaptive_instance_normalization(content_features, style_features[content_layer])

            if not torch.isfinite(target_features).all():
                raise RuntimeError("Target features contain NaN or Inf.")

            output_image = decoder(target_features)

            if not torch.isfinite(output_image).all():
                raise RuntimeError("Decoder output contains NaN or Inf.")

            output_features = encoder(output_image, style_layers)

            output_content_loss = content_loss(output_features[content_layer], target_features)
            output_style_loss = style_loss(output_features, style_features, style_layers)

            loss = output_content_loss * content_weight + output_style_loss * (1.0 - content_weight)

            if not torch.isfinite(output_content_loss):
                print("Content loss is invalid:", output_content_loss.item())
                raise RuntimeError("Invalid content loss.")

            if not torch.isfinite(output_style_loss):
                print("Style loss is invalid:", output_style_loss.item())
                raise RuntimeError("Invalid style loss.")

            if not torch.isfinite(loss):
                print("Total loss is invalid:", loss.item())
                raise RuntimeError("Invalid total loss.")

            optimizer.zero_grad()
            loss.backward()

            for name, param in decoder.named_parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    raise RuntimeError(f"Invalid gradient: {name}")

            optimizer.step()

            total_loss += loss.item()

        total_loss /= len(content_loader)

        print(f"Epoch [{epoch + 1}/{epochs}]")
        print(f"Loss total: {total_loss:.6e}")

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(decoder.state_dict(), save_path)

    return decoder