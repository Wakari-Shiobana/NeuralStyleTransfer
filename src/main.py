import argparse

from src.config import *
from src.models.vgg import VGG19FeatureExtractor
from src.utils.image import load_image, save_image
from src.utils.visualization import plot_loss, plot_learning_rate
from src.experiments.style_transfer import StyleTransfer

def parse_args():
    parser = argparse.ArgumentParser(description="Neural Style Transfer")

    parser.add_argument("-c", "--content", choices=("city", "park", "interior"), default="city")
    parser.add_argument("-s", "--style", choices=("impressionism", "anime", "ukiyoe"), default="impressionism")

    return parser.parse_args()

def main():
    # Prepare device and model
    print("Using device:", DEVICE)

    feature_extractor = VGG19FeatureExtractor().to(DEVICE)

    # load content and style images
    args = parse_args()

    content_path = CONTENT_DIR / f"{args.content}.jpg"
    style_path = STYLE_DIR / f"{args.style}.jpg"

    content_image = load_image(content_path, image_size=IMAGE_SIZE, device=DEVICE)
    style_image = load_image(style_path, image_size=IMAGE_SIZE, device=DEVICE)

    print(f"Load content image from {content_path}.")
    print(f"Load style image from {style_path}.")

    # Create style transfer
    transfer = StyleTransfer(
        content_image=content_image,
        style_image=style_image,
        feature_extractor=feature_extractor,
        content_layer=CONTENT_LAYER,
        style_layers=STYLE_LAYERS,
        content_weight=CONTENT_WEIGHT,
        style_weight=STYLE_WEIGHT
    )

    # Optimize
    output, loss_history, learning_rates = transfer.optimize(
        num_steps=NUM_STEPS,
        learning_rate=LEARNING_RATE,
        optimizer_type=OPTIMIZER_TYPE,
        use_scheduler=USE_SCHEDULER,
        weight_decay=WEIGHT_DECAY,
        eta_min=ETA_MIN,
        log_interval=LOG_INTERVAL
    )

    # Save images
    results_dir = RESULTS_DIR / f"{args.content}_{args.style}"
    results_dir.mkdir(parents=True, exist_ok=True)

    save_image(output, results_dir / OUTPUT_NAME)
    plot_loss(loss_history, log_scale=LOG_SCALE, save_path=results_dir / LOSS_CURVE_NAME)
    plot_learning_rate(learning_rates, save_path=results_dir / LEARNING_RATE_CURVE_NAME)

    print(f"Results saved to {results_dir}.")

if __name__ == "__main__":
    main()