import torch
from pathlib import Path

from src.models.vgg import VGG19FeatureExtractor
from src.utils.image import load_image, save_image
from src.utils.visualization import plot_loss
from src.experiments.laplacian_style_transfer import LaplacianStyleTransfer

def test_laplacian_style_transfer():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    content_image = load_image("assets/content/city.jpg", device=device)
    style_image = load_image("assets/style/impressionism.jpg", device=device)
    extractor = VGG19FeatureExtractor().to(device)

    transfer = LaplacianStyleTransfer(content_image, style_image, extractor)

    output, loss_history = transfer.optimize(num_steps=100, learning_rate=1e-4, optimizer_type="adamw", use_scheduler=True, log_interval=10)

    save_dir = Path("results/test/test_laplacian_style_transfer")
    save_dir.mkdir(parents=True, exist_ok=True)

    save_image(output, save_path=save_dir / "output.png")
    plot_loss(loss_history, save_path=save_dir / "loss_curve.png")
    plot_loss(loss_history, log_scale=True, save_path=save_dir / "loss_curve_log.png")

if __name__ == "__main__":
    test_laplacian_style_transfer()