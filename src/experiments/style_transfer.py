import torch

from src.losses.content_loss import content_loss
from src.losses.style_loss import multi_layer_style_loss

class StyleTransfer:
    def __init__(self, content_image, style_image, feature_extractor, content_layer="relu4_2", style_layers=None, content_weight: float=1e-3):
        if style_layers is None:
            style_layers = [
                "relu1_1",
                "relu2_1",
                "relu3_1",
                "relu4_1",
                "relu5_1"
            ]

        self.content_image = content_image
        self.style_image = style_image
        self.feature_extractor = feature_extractor
        self.content_layer = content_layer
        self.style_layers = list(style_layers)
        self.content_weight = content_weight
        self.style_weight = 1.0 - content_weight

        with torch.no_grad():
            content_features = self.feature_extractor(self.content_image, layers=[self.content_layer])
        self.content_features = content_features[self.content_layer]

        with torch.no_grad():
            style_features = self.feature_extractor(self.style_image, layers=self.style_layers)
        self.style_features = style_features

    def initialize_output(self):
        self.output_image = self.content_image.clone()
        self.output_image.requires_grad_(True)

    def compute_loss(self):
        output_features = self.feature_extractor(self.output_image, layers=[self.content_layer] + self.style_layers)

        output_content_features = output_features[self.content_layer]

        output_content_loss = content_loss(output_content_features, self.content_features)
        output_style_loss = multi_layer_style_loss(output_features, self.style_features, self.style_layers)

        weighted_content_loss = self.content_weight * output_content_loss
        weighted_style_loss = self.style_weight * output_style_loss

        total_loss = weighted_content_loss + weighted_style_loss

        return total_loss, output_content_loss, output_style_loss, weighted_content_loss, weighted_style_loss

    def optimize(self, num_steps: int=1000, learning_rate: float=1e-4, optimizer_type: str="adam", use_scheduler: bool=False, weight_decay: float=0.0, eta_min: float=1e-6, log_interval: int=50):
        if num_steps <= 0:
            raise ValueError("Number of steps must be positive.")

        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if log_interval <= 0:
            raise ValueError("Log interval must be positive.")

        self.initialize_output()

        if optimizer_type == "adam":
            optimizer = torch.optim.Adam([self.output_image], lr=learning_rate)
        elif optimizer_type == "adamw":
            optimizer = torch.optim.AdamW([self.output_image], lr=learning_rate, weight_decay=weight_decay)
        else:
            raise ValueError("Unsupported optimizer.")

        if use_scheduler:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=num_steps, eta_min=eta_min)
        
        loss_history = {
            "total": [],
            "content": [],
            "style": [],
            "weighted_content": [],
            "weighted_style": []
        }

        for step in range(num_steps):
            optimizer.zero_grad()

            total_loss, output_content_loss, output_style_loss, weighted_content_loss, weighted_style_loss = self.compute_loss()

            total_loss.backward()
            optimizer.step()

            with torch.no_grad():
                self.output_image.clamp_(0.0, 1.0)

            loss_history["total"].append(total_loss.item())
            loss_history["content"].append(output_content_loss.item())
            loss_history["style"].append(output_style_loss.item())
            loss_history["weighted_content"].append(weighted_content_loss.item())
            loss_history["weighted_style"].append(weighted_style_loss.item())

            if use_scheduler:
                scheduler.step()

            if (step + 1) % log_interval == 0 or (step == 0 or step + 1 == num_steps):
                print(
                    f"Step [{step+1}/{num_steps}] "
                    f"Total loss: {total_loss.item():.6e}, "
                    f"Content loss: {output_content_loss.item():.6e}, "
                    f"Style loss: {output_style_loss.item():.6e}"
                )

        return self.output_image.detach(), loss_history