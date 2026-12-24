import argparse

from configs.main_config import CONFIG
from src.models.vgg import VGG19FeatureExtractor
from src.models.decoder import Decoder
from src.utils.image import load_image, save_image
from src.utils.visualization import show_image, plot_loss
from src.experiments.style_transfer import StyleTransfer
from src.experiments.laplacian_style_transfer import LaplacianStyleTransfer
from src.experiments.adain_style_transfer import AdaINStyleTransfer

def parse_args():
    parser = argparse.ArgumentParser(description="Neural Style Transfer")

    parser.add_argument("-c", "--content", choices=("city", "park", "interior"), default="city", help="Content type")
    parser.add_argument("-s", "--style", choices=("impressionism", "anime", "ukiyoe"), default="impressionism", help="Style type")
    parser.add_argument("-m", "--method", choices=("nst", "laplacian", "adain"), default="nst", help="Style transfer method")

    return parser.parse_args()

def main():
    args = parse_args()

    # Prepare device and model
    print("Using device:", CONFIG["device"])

    feature_extractor = VGG19FeatureExtractor().to(CONFIG["device"])

    # load content and style images
    print(f"Content: {args.content}, Style: {args.style}")
    print(f"Style transfer method: {args.method}")

    content_path = CONFIG["content_dir"] / f"{args.content}.jpg"
    content_image = load_image(content_path, image_size=CONFIG["image_size"], center_crop=(args.method != "adain"), device=CONFIG["device"])
    print(f"Load content image from {content_path}.")

    style_path = CONFIG["style_dir"] / f"{args.style}.jpg"
    style_image = load_image(style_path, image_size=CONFIG["image_size"], center_crop=(args.method != "adain"), device=CONFIG["device"])
    print(f"Load style image from {style_path}.")

    result_dir = CONFIG["result_dir"] / f"{args.content}_{args.style}_{args.method}"

    # Create style transfer
    if args.method == "adain":
        decoder = Decoder().to(CONFIG["device"])
        transfer = AdaINStyleTransfer(
            encoder=feature_extractor,
            decoder=decoder,
            checkpoint_path=CONFIG["checkpoint_dir"] / CONFIG["checkpoint_name"],
            device=CONFIG["device"]
        )
        output = transfer.stylize(
            content_image=content_image,
            style_image=style_image,
            layer=CONFIG["adain_layer"],
            alpha=CONFIG["alpha"]
        )

    else:
        if args.method == "laplacian":
            transfer = LaplacianStyleTransfer(
                content_image=content_image,
                style_image=style_image,
                feature_extractor=feature_extractor,
                content_layer=CONFIG["content_layer"],
                style_layers=CONFIG["style_layers"],
                content_weight=CONFIG["content_weight"],
                laplacian_weight=CONFIG["laplacian_weight"]
            )
        else:
            transfer = StyleTransfer(
                content_image=content_image,
                style_image=style_image,
                feature_extractor=feature_extractor,
                content_layer=CONFIG["content_layer"],
                style_layers=CONFIG["style_layers"],
                content_weight=CONFIG["content_weight"]
            )

        output, loss_history = transfer.optimize(
            num_steps=CONFIG["num_steps"],
            learning_rate=CONFIG["learning_rate"],
            optimizer_type=CONFIG["optimizer_type"],
            use_scheduler=CONFIG["use_scheduler"],
            weight_decay=CONFIG["weight_decay"],
            eta_min=CONFIG["eta_min"],
            log_interval=CONFIG["log_interval"]
        )

        loss_curve_path = result_dir / CONFIG["loss_curve_name"]
        plot_loss(loss_history, log_scale=CONFIG["log_scale"], save_path=loss_curve_path)
        print(f"Loss curve saved to {loss_curve_path}.")

    output_path = result_dir / CONFIG["output_name"]
    save_image(output, output_path)
    print(f"Output saved to {output_path}.")

    show_image(output, title="Output")

if __name__ == "__main__":
    main()