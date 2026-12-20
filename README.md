# Neural Style Transfer
This is an implementation of Neural Style Transfer (NST) using PyTorch and a pretrained VGG-19 network.
This project explores image style transfer by combining the content of one image with the visual style of another. It also provides a foundation for Laplacian-based style transfer and further structural-preservation experiments.
This is the final project of the course "Computer Vision" for the fall semester of 2026 in Peking University. You can check its requirement in [Computer Vision 26Fall Projects](https://kailsnkmr1.feishu.cn/wiki/T6Q4w1S6IihGGikNq9Hc1zRynSg/).

## Features
- Pretrained VGG-19 feature extraction.
- Content loss based on feature representations.
- Style loss based on Gram matrices.
- Image optimization using Adam or AdamW.
- Optional Cosine Annealing learning rate scheduler.
- Loss and learning rate visualization.
- Configurable content and style images through command-line arguments.

## Project Structure
NeuralStyleTransfer/
├── assets/                 # Input images (not tracked by Git)
│   ├── content/
│   └── style/
├── src/
│   ├── models/
│   │   └── vgg.py
│   ├── losses/
│   │   ├── content_loss.py
│   │   ├── style_loss.py
│   │   └── laplacian_loss.py
│   ├── experiments/
│   │   ├── style_transfer.py
│   │   ├── lapstyle.py
│   │   └── extension.py
│   ├── utils/
│   │   ├── image.py
│   │   └── visualization.py
│   ├── config.py
│   └── main.py
├── tests/
├── results/                # Generated results (not tracked by Git)
├── .gitattributes
├── .gitignore
└── README.md

## Requirements
- Python 3.10+
- PyTorch
- Torchvision
- NumPy
- Pillow
- Matplotlib
A cuda-compatible GPU is recommended but not required.

**Installation**
Clone the repository:
<<<<<<< HEAD

git clone <repository-url>
=======
```shell
git clone https://github.com/Wakari-Shiobana/NeuralStyleTransfer.git
>>>>>>> 3172014 (Add content loss normalization)
cd NeuralStyleTransfer
```
Create and activate a virtual environment if desired:
```shell
python -m venv .venv
```
Install the dependencies:
```shell
pip install torch torchvision numpy pillow matplotlib
```
For GPU acceleration, install a PyTorch version compatible with your CUDA environment. Refer to [Official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Preparation
The assets/ directory is excluded from version control through [gitignore](.gitignore) for license consideration. After cloning the repository, you must create the assets/ directory yourself and prepare the following structure:
assets/
├── content/
│   ├── city.jpg
│   ├── park.jpg
│   └── interior.jpg
└── style/
    ├── impressionism.jpg
    ├── ukiyoe.jpg
    └── anime.jpg
You can use your own images or other suitable images as input.
The default image resolution is 512 * 512. Images are resized and centre-cropped while preserving their aspect ratio.

## Usage
Run the style transfer program from the project root:
```shell
python -m src.main -c city -s impressionism
```
For another combination:
```shell
python -m src.main -c park -s anime
```
View available command-line arguments:
```shell
python -m src.main --help
```
## Results
Results are organized by content-style image pairs.
For example, running:
```shell
python -m src.main -c park -s impressionism
```
produces the following directory structure:
results/
└── park_impressionism/
    ├── output.png
    ├── loss_curve.png
    └── learning_rate_curve.png
Each experiment directory contains:
- output.png: Generated stylized image.
- loss_curve: Total, content and style loss curves.
- learning_rate_curve: Learning rate schedule.
The results/ directory is excluded from version control.

## Experiments
The project is organized around the following experimental tasks assigned by project requirement:
- Task 1 — Neural Style Transfer: Study the effects of content/style loss weights and VGG feature layers.
- Task 2 — Laplacian-based Style Transfer: Incorporate Laplacian constraints and investigate their influence on structural preservation.
- Task 3 — Extension: Explore methods for better preserving image structure, such as multi-scale Laplacian constraints or edge-based losses.

## License
This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.

Hope you a nice adventure through my project!