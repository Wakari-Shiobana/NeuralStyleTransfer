# Neural Style Transfer
This is an implementation of Neural Style Transfer (NST) using PyTorch and a pretrained VGG-19 network.
This project explores image style transfer by combining the content of one image with the visual style of another. It implements three approaches: Gatys' Neural Style Transfer, Laplacian-based Style Transfer, and Adaptive Instance Normalization (AdaIN).
This is the final project of the course "Computer Vision" for the fall semester of 2026 at Peking University. You can check its requirement in [Computer Vision 26Fall Projects](https://kailsnkmr1.feishu.cn/wiki/T6Q4w1S6IihGGikNq9Hc1zRynSg/).

## Features
- Pretrained VGG-19 feature extraction.
- Content loss based on feature representations.
- Style loss based on Gram matrices for Gatys' Neural Style Transfer.
- Image optimization using Adam or AdamW.
- Optional Cosine Annealing learning rate scheduler.
- Loss and learning rate visualization.
- Configurable content and style images through command-line arguments.

## Project Structure
NeuralStyleTransfer/
├── assets/
│   ├── content/
│   │   ├── city.jpg
│   │   ├── park.jpg
│   │   └── interior.jpg
│   └── style/
│       ├── impressionism.jpg
│       ├── ukiyoe.jpg
│       └── anime.jpg
├── checkpoints/              # Trained model checkpoints
├── data/
│   ├── content/              # Content training images
│   ├── style/                # Style training images
│   └── filter/               # Filtered image path caches
├── configs/
│   ├── main_config.py
│   ├── train_config.py
│   └── filter_config.py
├── src/
│   ├── models/
│   │   ├── vgg.py
│   │   └── decoder.py
│   ├── losses/
│   │   ├── content_loss.py
│   │   ├── style_loss.py
│   │   ├── laplacian_loss.py
│   │   └── adain_loss.py
│   ├── operations/
│   │   └── adain.py
│   ├── experiments/
│   │   ├── style_transfer.py
│   │   ├── laplacian_style_transfer.py
│   │   └── adain_style_transfer.py
│   ├── training/
│   │   └── train_decoder.py
│   ├── datasets/
│   │   └── image_dataset.py
│   ├── utils/
│   │   ├── image.py
│   │   └── image_filter.py
│   ├── main.py
│   ├── run_filter.py
│   └── run_training.py
├── tests/
├── results/                  # Generated results
├── .gitattributes
├── .gitignore
├── LICENSE
└── README.md

## Requirements
- Python 3.10+
- PyTorch
- Torchvision
- NumPy
- Pillow
- Matplotlib
- tqdm
A cuda-compatible GPU is recommended but not required.

**Installation**
Clone the repository:
```shell
git clone https://github.com/Wakari-Shiobana/NeuralStyleTransfer.git
cd NeuralStyleTransfer
```
Create and activate a virtual environment if desired:
```shell
python -m venv .venv
```
Install the dependencies:
```shell
pip install torch torchvision numpy pillow matplotlib tqdm
```
For GPU acceleration, install a PyTorch version compatible with your CUDA environment. Refer to the [Official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Preparation
The assets/ and data/ directory is excluded from version control. After cloning the repository, you must create the assets/ directory yourself and prepare the following structure:
assets/
├── content/
│   ├── city.jpg
│   ├── park.jpg
│   └── interior.jpg
└── style/
    ├── impressionism.jpg
    ├── ukiyoe.jpg
    └── anime.jpg
data/
├── content/
└── style/
You can use your own images or other suitable images as input and AdaIN decoder train data.
The default image resolution is 512 * 512. Images are resized and centre-cropped while preserving their aspect ratio. The training image resolution can be configured separately.

## Usage
Run the style transfer program from the project root:
**Gatys' Neural Style Transfer**
```shell
python -m src.main -c city -s impressionism -m nst
```
**Laplacian-based Style Transfer**
```shell
python -m src.main -c city -s impressionism -m laplacian
```
**AdaIN Style Transfer**
```shell
python -m src.main -c city -s impressionism -m laplacian
```
For another combination:
```shell
python -m src.main -c park -s anime -m nst
```
View available command-line arguments:
```shell
python -m src.main --help
```

## Training the AdaIN Decoder
Unlike optimization-based style transfer method, AdaIN uses a trainable Decoder to reconstruct stylized images from transformed feature representations.
The training process consists two steps.

1. Filter training images
```shell
python -m src.run_filter
```
This scans the content and style image directories, filters invalid or oversized images, and saves the valid image paths to cache files.

2. Train the Decoder
```shell
python -m src.run_training
```
The training script loads the filtered image paths, extracts features using a pretrained VGG-19 network, applies Adaptive Instance Normalization, and trains Decoder using content and style losses.
The trained Decoder checkpoint is saved in the checkpoints/ directory.

## Results
Results are organized by content-style-method tuples.
For example, running:
```shell
python -m src.main -c park -s impressionism -m nst
```
produces the following directory structure:
results/
└── park_impressionism_nst/
    ├── output.png
    └── loss_curve.png
Each experiment directory may contain:
- output.png: Generated stylized image.
- loss_curve: Total, content and style loss curves if using optimization-based style transfer method.
The results/ directory is excluded from version control.

## Experiments
The project is organized around the following experimental tasks assigned by project requirement:
- Task 1 — Neural Style Transfer: Study the effects of content/style loss weights and VGG feature layers.
- Task 2 — Laplacian-based Style Transfer: Incorporate Laplacian constraints and investigate their influence on structural preservation.
- Task 3 — Extension: Explore methods for better preserving image structure, such as multi-scale Laplacian constraints or edge-based losses.

## License
This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.

Hope you have a nice adventure through my project!