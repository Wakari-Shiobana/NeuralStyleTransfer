import torch
from pathlib import Path

from src.models.vgg import VGG19FeatureExtractor
from src.utils.image import load_image, save_image
from src.utils.visualization import plot_loss
from src.experiments.style_transfer import StyleTransfer

def test_style_transfer():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    content_image = load_image("assets/content/city.jpg", device=device)
    style_image = load_image("assets/style/impressionism.jpg", device=device)
    extractor = VGG19FeatureExtractor().to(device)

    transfer = StyleTransfer(content_image, style_image, extractor)

    print("Content Features:", transfer.content_features.shape)
    for layer, features in transfer.style_features.items():
        print(layer, features.shape)

    print("Initialization test passed.")

    transfer.initialize_output()

    print("Output shape:", transfer.output_image.shape)
    print("Requires grad:", transfer.output_image.requires_grad)
    print("Is leaf:", transfer.output_image.is_leaf)

    assert transfer.output_image.shape == (1, 3, 512, 512)
    assert transfer.output_image.requires_grad
    assert transfer.output_image.is_leaf

    print("Output initialization test passed.")

    losses = transfer.compute_loss()

    for name, loss in losses.items():
        print(f"Loss {name}: {loss.item():.6e}")
        assert loss.requires_grad

    print("Loss computation test passed.")

    output, loss_history = transfer.optimize(num_steps=100, learning_rate=1e-4, optimizer_type="adamw", use_scheduler=True, log_interval=10)

    print("Output shape:", output.shape)
    print("Output range:", output.min().item(), output.max().item())

    print("Optimization test passed.")

    save_dir = Path("results/test/test_style_transfer")
    save_dir.mkdir(parents=True, exist_ok=True)

    save_image(output, save_path=save_dir / "output.png")
    plot_loss(loss_history, save_path=save_dir / "loss_curve.png")
    plot_loss(loss_history, log_scale=True, save_path=save_dir / "loss_curve_log.png")

    print("Curve visualization test passed.")

if __name__ == "__main__":
    test_style_transfer()