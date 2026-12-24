import torch

from src.losses.laplacian_loss import laplacian_filter, laplacian_loss
from src.experiments.style_transfer import StyleTransfer

class LaplacianStyleTransfer(StyleTransfer):
    def __init__(self, *args, laplacian_weight: float=1.0, **kwargs):
        super(LaplacianStyleTransfer, self).__init__(*args, **kwargs)

        self.laplacian_weight = laplacian_weight

        with torch.no_grad():
            self.content_laplacian = laplacian_filter(self.content_image)

    def compute_loss(self, *args, **kwargs):
        losses = super(LaplacianStyleTransfer, self).compute_loss(*args, **kwargs)

        output_laplacian = laplacian_filter(self.output_image)
        output_laplacian_loss = laplacian_loss(output_laplacian, self.content_laplacian)
        weighted_laplacian_loss = self.laplacian_weight * output_laplacian_loss

        losses["total"] += weighted_laplacian_loss
        losses["laplacian"] = output_laplacian_loss
        losses["weighted_laplacian"] = weighted_laplacian_loss

        return losses