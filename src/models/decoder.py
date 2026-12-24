import torch.nn as nn

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.ReflectionPad2d(1),
        nn.Conv2d(in_channels, out_channels, kernel_size=3),
        nn.ReLU(inplace=True)
    )

class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()

        self.decoder = nn.Sequential(
            conv_block(512, 256),

            nn.Upsample(scale_factor=2, mode="nearest"),

            conv_block(256, 256),
            conv_block(256, 256),
            conv_block(256, 256),
            conv_block(256, 256),
            conv_block(256, 128),

            nn.Upsample(scale_factor=2, mode="nearest"),

            conv_block(128, 128),
            conv_block(128, 64),

            nn.Upsample(scale_factor=2, mode="nearest"),

            conv_block(64, 64),

            nn.ReflectionPad2d(1),
            nn.Conv2d(64, 3, kernel_size=3)
        )

    def forward(self, x):
        return self.decoder(x)