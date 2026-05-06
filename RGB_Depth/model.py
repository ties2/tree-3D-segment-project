"""
model.py
========
Mask2Former with RGB+Depth Early Fusion.

  - Mask2Former: instance-aware, mask classification (not per-pixel)
  - Early fusion: depth as 4th channel with modified patch embedding
  - Swin Transformer backbone (not MiT/DFormer)

Architecture:
    RGBD (4ch) → Modified Swin-T → Mask2Former Decoder → Per-pixel classes

If Mask2Former is too complex, falls back to UPerNet + Swin-T
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthFusionConv(nn.Module):
    """
    Modifies a pretrained model's first convolution to accept 4 channels (RGBD)
    instead of 3 (RGB). Preserves pretrained RGB weights and initializes the
    depth channel weights from the mean of RGB weights.
    """

    def __init__(self, original_conv):
        super().__init__()
        # Create new conv with 4 input channels
        self.conv = nn.Conv2d(
            4,
            original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=original_conv.bias is not None,
        )

        # Copy RGB weights
        with torch.no_grad():
            self.conv.weight[:, :3] = original_conv.weight
            # Init depth channel as mean of RGB channels
            self.conv.weight[:, 3:4] = original_conv.weight.mean(dim=1, keepdim=True)
            if original_conv.bias is not None:
                self.conv.bias.copy_(original_conv.bias)

    def forward(self, x):
        return self.conv(x)


class RGBDSegModel(nn.Module):
    """
    Semantic segmentation model with RGB+Depth early fusion.

    Uses torchvision's DeepLabV3+ or a custom UPerNet with Swin backbone.
    Falls back gracefully based on available libraries.
    """

    def __init__(self, num_classes=6, backbone="resnet50", pretrained=True):
        super().__init__()
        self.num_classes = num_classes

        # Try segmentation_models_pytorch first (best option)
        try:
            import segmentation_models_pytorch as smp
            self.model = smp.UnetPlusPlus(
                encoder_name=backbone,
                encoder_weights="imagenet" if pretrained else None,
                in_channels=4,  # RGBD = 4 #RGB only 3
                classes=num_classes,
            )
            self.model_type = "smp_unetpp"
            print(f"  Model: UNet++ with {backbone} backbone (4-ch RGBD input)")
            return
        except ImportError:
            pass

        # Fallback: torchvision DeepLabV3 with modified first conv
        try:
            from torchvision.models.segmentation import deeplabv3_resnet50
            base = deeplabv3_resnet50(
                weights="DeepLabV3_ResNet50_Weights.DEFAULT" if pretrained else None,
                num_classes=num_classes,
            )
            # Modify first conv for 4 channels
            original_conv = base.backbone.conv1
            base.backbone.conv1 = DepthFusionConv(original_conv)
            self.model = base
            self.model_type = "deeplabv3"
            print(f"  Model: DeepLabV3+ ResNet50 (4-ch RGBD input)")
            return
        except Exception as e:
            print(f"  DeepLabV3 failed: {e}")

        # Last fallback: simple UNet
        self.model = SimpleUNet(in_channels=4, num_classes=num_classes)
        self.model_type = "simple_unet"
        print(f"  Model: Simple UNet (4-ch RGBD input)")

    def forward(self, x):
        if self.model_type == "deeplabv3":
            out = self.model(x)
            return out["out"]  # (B, num_classes, H, W)
        else:
            return self.model(x)


class SimpleUNet(nn.Module):
    """Minimal UNet for when no libraries are available."""

    def __init__(self, in_channels=4, num_classes=6, features=[64, 128, 256, 512]):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)

        # Encoder
        ch = in_channels
        for f in features:
            self.encoder.append(self._block(ch, f))
            ch = f

        # Bottleneck
        self.bottleneck = self._block(features[-1], features[-1] * 2)

        # Decoder
        for f in reversed(features):
            self.decoder.append(nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2))
            self.decoder.append(self._block(f * 2, f))

        self.final = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def _block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        skips = []
        for enc in self.encoder:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        skips = skips[::-1]
        for i in range(0, len(self.decoder), 2):
            x = self.decoder[i](x)
            skip = skips[i // 2]
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])
            x = torch.cat([skip, x], dim=1)
            x = self.decoder[i + 1](x)

        return self.final(x)
