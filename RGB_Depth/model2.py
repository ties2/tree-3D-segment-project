"""
model.py
========
RGBD Semantic Segmentation — Dual-Encoder with Attention Fusion.

5 improvements over the previous single-encoder 4ch concat approach:

  1. DUAL ENCODER: Separate RGB (ResNet50) and Depth (ResNet34) encoders.
     RGB encoder uses full ImageNet pretraining. Depth encoder is lighter
     (ResNet34) because depth has less texture detail but more geometry.

  2. CROSS-MODAL ATTENTION FUSION: At each encoder scale, RGB and depth
     features are fused via channel attention (SE-style squeeze-excitation).
     This lets the network learn *where* depth is reliable and *where*
     to trust RGB — critical for orchard scenes where depth fails on
     thin wires but RGB fails on overlapping branches.

  3. BOUNDARY-AWARE HEAD: An auxiliary head that predicts object edges.
     Thin structures (wires = 1–3px, twigs) are essentially ALL boundary,
     so this forces the network to learn fine-grained edge features.

  4. DEEP SUPERVISION: Intermediate decoder stages also produce predictions,
     providing gradient signal at multiple resolutions. Helps with the
     extreme class imbalance (background >> tree structures).

  5. COMBINED LOSS: CrossEntropy (class-weighted) + Dice (overlap) +
     Boundary (edge recall). Each addresses a different failure mode.

Architecture:
    RGB (3ch) ──→ ResNet50 ──→ [F1, F2, F3, F4] ──┐
                                                     ├──→ Attention Fusion ──→ UNet++ Decoder ──→ Seg Head (6 classes)
    Depth (1ch) → ResNet34 ──→ [D1, D2, D3, D4] ──┘                                        └──→ Boundary Head (edges)

Fully backward compatible with train.py — same forward() interface.

Usage:
    model = RGBDSegModel(num_classes=6, backbone="resnet50", pretrained=True)
    output = model(rgbd_tensor)  # (B, 4, H, W) → (B, 6, H, W)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── 1. CHANNEL ATTENTION (Squeeze-Excitation) ─────────────────────

class ChannelAttention(nn.Module):
    """
    Squeeze-Excitation block: learns per-channel importance weights.
    Used after fusing RGB + Depth features to let the network decide
    which channels (from which modality) matter at each spatial location.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excite = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, C, _, _ = x.shape
        w = self.squeeze(x).view(B, C)
        w = self.excite(w).view(B, C, 1, 1)
        return x * w


# ─── 2. CROSS-MODAL FUSION MODULE ──────────────────────────────────

class CrossModalFusion(nn.Module):
    """
    Fuses RGB and Depth features at one encoder scale.

    Strategy:
      1. Project both to same channel dim (if different)
      2. Concatenate along channel axis
      3. 1×1 conv to reduce back
      4. Channel attention to learn cross-modal importance
      5. Residual connection from RGB branch (dominant modality)
    """
    def __init__(self, rgb_channels, depth_channels, out_channels):
        super().__init__()
        # Project depth to match RGB channels if needed
        self.depth_proj = nn.Sequential(
            nn.Conv2d(depth_channels, rgb_channels, 1, bias=False),
            nn.BatchNorm2d(rgb_channels),
        ) if depth_channels != rgb_channels else nn.Identity()

        # Fusion conv: concat → compress
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(rgb_channels * 2, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Channel attention on fused features
        self.attention = ChannelAttention(out_channels)

        # Residual projection if dimensions change
        self.residual = nn.Sequential(
            nn.Conv2d(rgb_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ) if rgb_channels != out_channels else nn.Identity()

    def forward(self, rgb_feat, depth_feat):
        # Align spatial dimensions (depth map may differ slightly)
        if depth_feat.shape[2:] != rgb_feat.shape[2:]:
            depth_feat = F.interpolate(
                depth_feat, size=rgb_feat.shape[2:], mode="bilinear", align_corners=False
            )

        d = self.depth_proj(depth_feat)
        fused = torch.cat([rgb_feat, d], dim=1)
        fused = self.fuse_conv(fused)
        fused = self.attention(fused)

        # Residual from RGB (dominant modality)
        return fused + self.residual(rgb_feat)


# ─── 3. DECODER BLOCK ──────────────────────────────────────────────

class DecoderBlock(nn.Module):
    """
    Single decoder block: upsample + concat skip + conv + conv.
    Includes optional dropout for regularization (important with small datasets).
    """
    def __init__(self, in_channels, skip_channels, out_channels, dropout=0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        total_in = in_channels // 2 + skip_channels
        self.conv = nn.Sequential(
            nn.Conv2d(total_in, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ─── 4. BOUNDARY DETECTION HEAD ────────────────────────────────────

class BoundaryHead(nn.Module):
    """
    Auxiliary head that predicts object boundaries.

    Why this matters for your project:
      - Wires are 1–3 pixels wide → they are ENTIRELY boundary
      - Branch_v2 edges against background are critical for accurate IoU
      - Forces the network to learn high-frequency edge features

    The boundary ground truth is generated from segmentation masks
    automatically (no extra annotation needed).
    """
    def __init__(self, in_channels, mid_channels=64):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 1, 1),  # binary: edge or not
        )

    def forward(self, x):
        return self.head(x)


# ─── 5. MAIN MODEL ─────────────────────────────────────────────────

class RGBDSegModel(nn.Module):
    """
    Dual-Encoder RGBD Segmentation Model with Attention Fusion.

    Args:
        num_classes: number of segmentation classes (default 6)
        backbone: encoder backbone name (default "resnet50")
        pretrained: use ImageNet pretrained weights
        deep_supervision: return intermediate predictions during training
        dropout: dropout rate in decoder (regularization for small datasets)

    Forward:
        Input:  (B, 4, H, W) — RGBD tensor [RGB normalized 0-1, Depth normalized 0-1]
        Output: (B, num_classes, H, W) — logits (or dict with aux outputs during training)
    """

    def __init__(self, num_classes=6, backbone="resnet50", pretrained=True,
                 deep_supervision=True, dropout=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.deep_supervision = deep_supervision

        # ── Try SMP dual-encoder approach first (best option) ──
        try:
            import segmentation_models_pytorch as smp

            # RGB encoder: strong backbone with ImageNet weights
            self.rgb_encoder = smp.encoders.get_encoder(
                backbone,
                in_channels=3,
                depth=5,
                weights="imagenet" if pretrained else None,
            )
            rgb_channels = self.rgb_encoder.out_channels  # [3, 64, 256, 512, 1024, 2048] for resnet50

            # Depth encoder: lighter backbone (depth has less texture complexity)
            depth_backbone = "resnet34" if "resnet" in backbone else backbone
            self.depth_encoder = smp.encoders.get_encoder(
                depth_backbone,
                in_channels=1,  # single-channel depth
                depth=5,
                weights="imagenet" if pretrained else None,
            )
            depth_channels = self.depth_encoder.out_channels  # [1, 64, 64, 128, 256, 512] for resnet34

            # Cross-modal fusion at each scale (skip first = stem)
            self.fusion_modules = nn.ModuleList()
            self.fused_channels = []
            for i in range(1, 6):  # scales 1–5
                r_ch = rgb_channels[i]
                d_ch = depth_channels[i]
                out_ch = r_ch  # keep RGB channel dims for decoder compatibility
                self.fusion_modules.append(CrossModalFusion(r_ch, d_ch, out_ch))
                self.fused_channels.append(out_ch)

            # Decoder (bottom-up with skip connections)
            # fused_channels = [64, 256, 512, 1024, 2048] for resnet50
            fc = self.fused_channels
            self.decoder4 = DecoderBlock(fc[4], fc[3], 256, dropout)  # 2048+1024 → 256
            self.decoder3 = DecoderBlock(256,   fc[2], 128, dropout)  # 256+512 → 128
            self.decoder2 = DecoderBlock(128,   fc[1], 64,  dropout)  # 128+256 → 64
            self.decoder1 = DecoderBlock(64,    fc[0], 32,  dropout)  # 64+64 → 32

            # Final segmentation head
            self.seg_head = nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, num_classes, 1),
            )

            # Boundary head (operates on early decoder features — high resolution)
            self.boundary_head = BoundaryHead(32, mid_channels=32)

            # Deep supervision heads (intermediate predictions)
            if deep_supervision:
                self.aux_head4 = nn.Conv2d(256, num_classes, 1)
                self.aux_head3 = nn.Conv2d(128, num_classes, 1)

            self.model_type = "dual_encoder"
            print(f"  Model: Dual-Encoder ({backbone} + resnet34) with Attention Fusion")
            print(f"  Features: cross-modal attention, boundary head, deep supervision")
            return

        except ImportError:
            pass

        # ── Fallback: SMP UNet++ with 4-channel input ──
        try:
            import segmentation_models_pytorch as smp
            self.model = smp.UnetPlusPlus(
                encoder_name=backbone,
                encoder_weights="imagenet" if pretrained else None,
                in_channels=4,
                classes=num_classes,
            )
            self.model_type = "smp_unetpp"
            print(f"  Model: UNet++ with {backbone} (4-ch RGBD fallback)")
            return
        except ImportError:
            pass

        # ── Last fallback: Simple UNet ──
        self.model = SimpleUNet(in_channels=4, num_classes=num_classes)
        self.model_type = "simple_unet"
        print(f"  Model: Simple UNet (4-ch RGBD fallback)")

    def forward(self, x):
        """
        Args:
            x: (B, 4, H, W) RGBD tensor

        Returns:
            During eval:  (B, num_classes, H, W) logits
            During train with deep_supervision:
                dict with 'seg', 'boundary', 'aux4', 'aux3'
        """
        if self.model_type == "dual_encoder":
            return self._forward_dual(x)
        elif self.model_type == "smp_unetpp":
            return self.model(x)
        elif self.model_type == "deeplabv3":
            return self.model(x)["out"]
        else:
            return self.model(x)

    def _forward_dual(self, x):
        B, _, H, W = x.shape
        rgb = x[:, :3]    # (B, 3, H, W)
        depth = x[:, 3:]  # (B, 1, H, W)

        # Encode separately
        rgb_features = self.rgb_encoder(rgb)      # list of 6 feature maps
        depth_features = self.depth_encoder(depth) # list of 6 feature maps

        # Fuse at each scale (skip index 0 = stem output)
        fused = []
        for i, fusion in enumerate(self.fusion_modules):
            f = fusion(rgb_features[i + 1], depth_features[i + 1])
            fused.append(f)

        # Decode (bottom-up)
        d4 = self.decoder4(fused[4], fused[3])  # 1/16
        d3 = self.decoder3(d4, fused[2])         # 1/8
        d2 = self.decoder2(d3, fused[1])         # 1/4
        d1 = self.decoder1(d2, fused[0])         # 1/2

        # Upsample to original resolution
        d1_up = F.interpolate(d1, size=(H, W), mode="bilinear", align_corners=False)

        # Main segmentation output
        seg_out = self.seg_head(d1_up)  # (B, num_classes, H, W)

        # During training: return auxiliary outputs for combined loss
        if self.training and self.deep_supervision:
            boundary_out = self.boundary_head(d1_up)  # (B, 1, H, W)
            aux4 = self.aux_head4(d4)  # (B, num_classes, H/16, W/16)
            aux3 = self.aux_head3(d3)  # (B, num_classes, H/8, W/8)
            return {
                "seg": seg_out,
                "boundary": boundary_out,
                "aux4": aux4,
                "aux3": aux3,
            }

        return seg_out


# ─── 6. COMBINED LOSS FUNCTION ─────────────────────────────────────

class CombinedLoss(nn.Module):
    """
    Multi-task loss designed for thin-structure segmentation.

    Components:
      1. CrossEntropy (class-weighted): handles class imbalance
      2. Dice Loss: optimizes IoU directly, good for small objects
      3. Boundary Loss: penalizes incorrect edges, critical for wires/branches
      4. Deep Supervision: auxiliary losses from intermediate decoder stages

    Weights can be tuned based on validation performance.
    """
    def __init__(self, num_classes=6, class_weights=None,
                 ce_weight=1.0, dice_weight=1.0, boundary_weight=0.5,
                 aux_weight=0.4):
        super().__init__()
        self.num_classes = num_classes
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.boundary_weight = boundary_weight
        self.aux_weight = aux_weight

        # Weighted CrossEntropy
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights if class_weights is not None else None
        )

        # Dice loss (per-class, then averaged)
        self.dice_loss = DiceLoss(num_classes)

        # Boundary loss (binary cross-entropy on edge prediction)
        self.boundary_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0]))

    def _compute_boundary_target(self, mask):
        """
        Generate boundary ground truth from segmentation mask.
        Uses Laplacian edge detection — no extra annotation required.

        A pixel is a boundary if any of its 4-neighbors has a different class.
        """
        # Pad to handle borders
        m = mask.float().unsqueeze(1)  # (B, 1, H, W)

        # Shift in 4 directions and check for class change
        pad = F.pad(m, [1, 1, 1, 1], mode="replicate")
        up    = pad[:, :, :-2, 1:-1]
        down  = pad[:, :, 2:,  1:-1]
        left  = pad[:, :, 1:-1, :-2]
        right = pad[:, :, 1:-1, 2:]

        boundary = ((m != up) | (m != down) | (m != left) | (m != right)).float()
        return boundary  # (B, 1, H, W)

    def forward(self, output, target):
        """
        Args:
            output: dict with 'seg', 'boundary', 'aux4', 'aux3' (during training)
                    OR (B, C, H, W) tensor (during eval / simple models)
            target: (B, H, W) long tensor with class indices
        """
        # Handle simple tensor output (fallback models or eval)
        if isinstance(output, torch.Tensor):
            return self.ce_loss(output, target)

        seg_out = output["seg"]
        total_loss = 0.0

        # 1. CrossEntropy on main segmentation
        ce = self.ce_loss(seg_out, target)
        total_loss += self.ce_weight * ce

        # 2. Dice loss on main segmentation
        dice = self.dice_loss(seg_out, target)
        total_loss += self.dice_weight * dice

        # 3. Boundary loss
        if "boundary" in output:
            boundary_pred = output["boundary"]  # (B, 1, H, W)
            boundary_target = self._compute_boundary_target(target)
            boundary_target = boundary_target.to(boundary_pred.device)
            bl = self.boundary_loss(boundary_pred, boundary_target)
            total_loss += self.boundary_weight * bl

        # 4. Deep supervision (auxiliary losses at lower resolutions)
        for key, weight in [("aux4", self.aux_weight), ("aux3", self.aux_weight * 0.75)]:
            if key in output:
                aux = output[key]
                aux_up = F.interpolate(aux, size=target.shape[1:], mode="bilinear", align_corners=False)
                aux_ce = self.ce_loss(aux_up, target)
                total_loss += weight * aux_ce

        return total_loss


class DiceLoss(nn.Module):
    """Soft Dice loss — directly optimizes the IoU-like metric."""
    def __init__(self, num_classes, smooth=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, pred, target):
        pred_soft = F.softmax(pred, dim=1)  # (B, C, H, W)
        target_oh = F.one_hot(target, self.num_classes)  # (B, H, W, C)
        target_oh = target_oh.permute(0, 3, 1, 2).float()  # (B, C, H, W)

        dims = (0, 2, 3)  # sum over batch, H, W
        intersection = (pred_soft * target_oh).sum(dim=dims)
        cardinality = pred_soft.sum(dim=dims) + target_oh.sum(dim=dims)

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


# ─── 7. SIMPLE UNET FALLBACK ───────────────────────────────────────

class SimpleUNet(nn.Module):
    """Minimal UNet for when no external libraries are available."""

    def __init__(self, in_channels=4, num_classes=6, features=[64, 128, 256, 512]):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)

        ch = in_channels
        for f in features:
            self.encoder.append(self._block(ch, f))
            ch = f

        self.bottleneck = self._block(features[-1], features[-1] * 2)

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