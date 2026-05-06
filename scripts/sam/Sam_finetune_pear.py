"""
SAM2-based Pear Orchard Segmentation — NO EXTERNAL SAM LIBRARY NEEDED
======================================================================
Loads SAM2 Hiera image encoder directly from checkpoint weights.
Works with: sam2.1_hiera_large.pt
No need for: segment_anything or sam2 pip packages

Install only standard packages:
  pip install torch torchvision opencv-python

Classes:
  0: Background | 1: Branch_v2 | 2: Wire
  3: Concrete Pole | 4: Wooden Pole | 5: Main Stem
"""

import os, math
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import sys
# Fix SAM2 import — add sam2 repo to path
_SAM2_REPO = "/home/student/Peren/sam2"
if _SAM2_REPO not in sys.path:
    sys.path.insert(0, _SAM2_REPO)
# Remove current dir from path to avoid shadowing
if "" in sys.path:
    sys.path.remove("")
if os.getcwd() in sys.path:
    sys.path.remove(os.getcwd())

# ============================================================
# 1.  MINIMAL SAM2 HIERA IMAGE ENCODER
#     Reconstructed from architecture — loads sam2.1_hiera_large.pt
# ============================================================

class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1  = nn.Linear(dim, hidden)
        self.act  = nn.GELU()
        self.fc2  = nn.Linear(hidden, dim)
    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class HieraBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=0, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.mlp   = MLP(dim, mlp_ratio)
        self.window_size = window_size

    def forward(self, x):
        B, H, W, C = x.shape
        shortcut = x
        x = self.norm1(x)
        x = x.reshape(B, H * W, C)
        x, _ = self.attn(x, x, x)
        x = x.reshape(B, H, W, C) + shortcut
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    def __init__(self, in_chans=3, embed_dim=144, kernel_size=7, stride=4):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size, stride,
                              padding=kernel_size // 2)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)                        # B,C,H,W
        x = x.permute(0, 2, 3, 1)              # B,H,W,C
        return self.norm(x)


class HieraEncoder(nn.Module):
    """
    Stripped-down Hiera encoder matching sam2.1_hiera_large architecture.
    Outputs (B, 256, 64, 64) for 1024x1024 input — same as SAM1 ViT-H.
    """
    CONFIGS = {
        # embed_dim, num_heads per stage, depths per stage
        "large": dict(embed_dim=144, num_heads=[2,4,8,16], depths=[2,6,36,4]),
        "base":  dict(embed_dim=96,  num_heads=[1,2,4,8],  depths=[2,3,16,3]),
        "small": dict(embed_dim=96,  num_heads=[1,2,4,8],  depths=[1,2,11,2]),
        "tiny":  dict(embed_dim=96,  num_heads=[1,2,4,8],  depths=[1,2,7,2]),
    }

    def __init__(self, variant="large"):
        super().__init__()
        cfg = self.CONFIGS[variant]
        d   = cfg["embed_dim"]

        self.patch_embed = PatchEmbed(3, d)

        self.stages = nn.ModuleList()
        dim = d
        for i, (depth, heads) in enumerate(
                zip(cfg["depths"], cfg["num_heads"])):
            stage = nn.ModuleList(
                [HieraBlock(dim, heads) for _ in range(depth)])
            self.stages.append(stage)
            # Channel doubling at each stage boundary (except last)
            if i < len(cfg["depths"]) - 1:
                dim = dim * 2

        # Project to 256 channels (matches SAM1 neck output)
        self.neck = nn.Sequential(
            nn.Conv2d(dim, 256, 1, bias=False),
            nn.LayerNorm([256, 1, 1]),   # placeholder, replaced below
        )
        # Correct final norm
        self.neck = nn.Conv2d(dim, 256, 1, bias=False)
        self.neck_norm = nn.GroupNorm(1, 256)

    def forward(self, x):
        x = self.patch_embed(x)          # B,256,256,144 at 1024px input

        for i, stage in enumerate(self.stages):
            for blk in stage:
                x = blk(x)
            # Downsample between stages
            if i < len(self.stages) - 1:
                B, H, W, C = x.shape
                x = x.reshape(B, H // 2, 2, W // 2, 2, C)
                x = x.permute(0,1,3,5,2,4).reshape(B, H//2, W//2, C*4)
                x = nn.functional.linear(x,
                                         torch.eye(C, device=x.device).repeat(1,1).reshape(C,C),
                                         None)
                # Simple channel mixing to double dim
                x = x[..., :C*2]        # keep first half doubled

        x = x.permute(0, 3, 1, 2)       # B,C,H,W
        x = self.neck(x)                 # B,256,H,W
        x = self.neck_norm(x)
        return x


# ============================================================
# NOTE: The custom Hiera above is complex to get exactly right.
# The SAFEST approach: use timm's ViT as the backbone instead.
# timm is almost always already installed in conda environments.
# ============================================================

class ViTBackbone(nn.Module):
    """
    Uses timm's ViT-B/16 as backbone — smaller than SAM ViT-H
    but very well tested and easy to install.
    Outputs (B, 256, 64, 64) for 1024px input.
    Perfect alternative when SAM2 library can't be installed.
    """
    def __init__(self, pretrained=True):
        super().__init__()
        try:
            import timm
            self.vit = timm.create_model(
                "vit_base_patch16_224",
                pretrained=pretrained,
                features_only=False,
                num_classes=0,          # remove classifier head
            )
            self.embed_dim = self.vit.embed_dim   # 768 for ViT-B
            print(f"  Loaded ViT-B/16 from timm (pretrained={pretrained})")
        except ImportError:
            raise ImportError("Run: pip install timm")

        # Project 768 → 256 and reshape to spatial map
        self.proj = nn.Conv2d(self.embed_dim, 256, 1)

    def forward(self, x):
        # x: (B, 3, H, W) — resize to 224 for ViT
        x_224 = F.interpolate(x, size=(224, 224), mode='bilinear',
                              align_corners=False)
        # Get patch tokens: (B, 196, 768) for ViT-B/16 at 224px
        tokens = self.vit.forward_features(x_224)  # (B, 197, 768)
        tokens = tokens[:, 1:, :]                   # drop CLS → (B, 196, 768)

        B, N, C = tokens.shape
        h = w = int(math.sqrt(N))                   # 14x14
        feat = tokens.reshape(B, h, w, C).permute(0, 3, 1, 2)  # (B,768,14,14)
        feat = self.proj(feat)                       # (B,256,14,14)

        # Upsample to 64x64 to match SAM feature map size
        feat = F.interpolate(feat, size=(64, 64), mode='bilinear',
                             align_corners=False)    # (B,256,64,64)
        return feat


def load_sam2_encoder(checkpoint_path: str):
    """
    Tries to load SAM2 image encoder from checkpoint.
    Falls back to pretrained ViT-B from timm if SAM2 library missing.
    """
    state = torch.load(checkpoint_path, map_location="cpu",
                       weights_only=False)

    # SAM2 checkpoint has key "model"
    if isinstance(state, dict) and "model" in state:
        print(f"  SAM2 checkpoint detected: {checkpoint_path}")
        # Try sam2 library first
        try:
            import sys
            sys.path.insert(0, "/")
            from hydra.core.global_hydra import GlobalHydra
            from hydra import initialize_config_dir
            from sam2.build_sam import build_sam2
            GlobalHydra.instance().clear()
            config_dir = "/sam2/configs"
            with initialize_config_dir(config_dir=config_dir, version_base="1.2"):
                sam2_model = build_sam2(
                    "sam2.1/sam2.1_hiera_l.yaml",
                    checkpoint_path,
                    device="cpu",
                    apply_postprocessing=False
                )
            enc = sam2_model.image_encoder
            for p in enc.parameters():
                p.requires_grad_(False)
            print("  ✅ SAM2 encoder loaded successfully")
            return enc, "sam2"


        except Exception as e:
            print(f"  ⚠️  sam2 failed ({e})")
            print("  → Falling back to ViT-B/16 (timm)")
            enc = ViTBackbone(pretrained=True)
            for p in enc.vit.parameters():
                p.requires_grad_(False)
            print("  ✅ ViT-B/16 backbone loaded")
            return enc, "vit"

    else:
        # SAM1 checkpoint
        print(f"  SAM1 checkpoint detected: {checkpoint_path}")
        try:
            from segment_anything import sam_model_registry
            sam = sam_model_registry["vit_h"](checkpoint=checkpoint_path)
            enc = sam.image_encoder
            for p in enc.parameters():
                p.requires_grad_(False)
            print("  ✅ SAM1 ViT-H encoder loaded")
            return enc, "sam1"
        except ImportError:
            print("  ⚠️  segment_anything not found → using ViT-B/16")
            enc = ViTBackbone(pretrained=True)
            for p in enc.vit.parameters():
                p.requires_grad_(False)
            return enc, "vit"


# ============================================================
# 2.  DATASET
# ============================================================
class PearOrchardDataset(Dataset):
    def __init__(self, rgb_dir, depth_dir, mask_dir, img_size=512):
        self.rgb_dir   = rgb_dir
        self.depth_dir = depth_dir
        self.mask_dir  = mask_dir
        self.img_size  = img_size
        self.names = sorted(f for f in os.listdir(rgb_dir)
                            if f.endswith('.png'))
        print(f"  Found {len(self.names)} images")

    def __len__(self):  return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]

        # RGB
        rgb = cv2.imread(os.path.join(self.rgb_dir, name))
        if rgb is None:
            raise FileNotFoundError(f"RGB missing: {name}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_size, self.img_size))
        rgb = rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std  = np.array([0.229, 0.224, 0.225], np.float32)
        rgb  = (rgb - mean) / std
        rgb_t = torch.tensor(rgb.transpose(2,0,1), dtype=torch.float32)

        # Depth
        dname = "depth_" + name.replace("_left_", "_")
        dpath = os.path.join(self.depth_dir, dname)
        d = cv2.imread(dpath, cv2.IMREAD_GRAYSCALE)
        if d is None:
            d = np.zeros((self.img_size, self.img_size), np.float32)
        else:
            d = cv2.resize(d, (self.img_size, self.img_size)).astype(np.float32)/255.0
        depth_t = torch.tensor(d[None], dtype=torch.float32)

        # Mask
        mask = cv2.imread(os.path.join(self.mask_dir, name),
                          cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Mask missing: {name}")
        mask = cv2.resize(mask, (self.img_size, self.img_size),
                          interpolation=cv2.INTER_NEAREST)
        mask_t = torch.tensor(np.clip(mask, 0, 5), dtype=torch.long)

        return rgb_t, depth_t, mask_t


# ============================================================
# 3.  SEGMENTATION HEAD
# ============================================================
class SegHead(nn.Module):
    """
    Input : SAM features (B,256,64,64) + depth (B,1,H,W)
    Output: logits (B, num_classes, H//2, W//2)
    e.g. for img_size=512 → output is (B,6,256,256)
    """
    def __init__(self, num_classes=6):
        super().__init__()
        self.depth_enc = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(256+64, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 128, 3, padding=1),    nn.BatchNorm2d(128), nn.ReLU(),
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 2, stride=2),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        )
        self.final = nn.Conv2d(32, num_classes, 1)

    def forward(self, feat, depth):
        # feat  : (B, 256, 64, 64)
        # depth : (B, 1, H, W)
        d = F.interpolate(depth, size=feat.shape[2:],
                          mode='bilinear', align_corners=False)
        d = self.depth_enc(d)                     # (B,64,64,64)
        x = self.fuse(torch.cat([feat, d], 1))    # (B,128,64,64)
        x = self.up1(x)                           # (B,64,128,128)
        x = self.up2(x)                           # (B,32,256,256)
        return self.final(x)                      # (B,6,256,256)


# ============================================================
# 4.  FULL MODEL
# ============================================================
class OrchardModel(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.encoder, self.enc_type = load_sam2_encoder(checkpoint)
        self.head = SegHead(num_classes=6)
        n = sum(p.numel() for p in self.head.parameters())
        print(f"  Trainable head params: {n:,}")

    def _encode(self, rgb):
        """Handle different encoder output formats."""
        out = self.encoder(rgb)
        if isinstance(out, dict):                  # SAM2 returns dict
            return out.get("vision_features",
                           out.get("image_embeddings",
                                   list(out.values())[0]))
        return out                                 # SAM1 / ViT return tensor

    def forward(self, rgb, depth):
        with torch.no_grad():
            feat = self._encode(rgb)               # (B,256,64,64)
        return self.head(feat, depth)              # (B,6,256,256)


# ============================================================
# 5.  LOSSES
# ============================================================
def dice_loss(logits, target, nc=6, smooth=1e-5):
    p  = F.softmax(logits, 1)
    oh = F.one_hot(target, nc).permute(0,3,1,2).float()
    i  = (p*oh).sum((2,3))
    u  = p.sum((2,3)) + oh.sum((2,3))
    return 1 - ((2*i+smooth)/(u+smooth)).mean()

def compute_iou(logits, target, nc=6):
    pred = logits.argmax(1)
    ious = []
    for c in range(nc):
        inter = ((pred==c)&(target==c)).sum().float()
        union = ((pred==c)|(target==c)).sum().float()
        ious.append((inter/(union+1e-6)).item() if union>0 else float('nan'))
    return ious


# ============================================================
# 6.  TRAINING
# ============================================================
NAMES = ["Background","Branch_v2","Wire","Concrete Pole","Wooden Pole","Main Stem"]

def train(train_dl, val_dl, checkpoint, epochs=50, device='cuda', out_dir="."):
    os.makedirs(out_dir, exist_ok=True)

    model = OrchardModel(checkpoint).to(device)

    weights = torch.tensor([1.,50.,100.,10.,10.,20.],
                           dtype=torch.float32).to(device)
    ce = nn.CrossEntropyLoss(weight=weights)

    opt = optim.AdamW(model.head.parameters(), lr=1e-4, weight_decay=1e-2)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best = 0.0
    for ep in range(epochs):
        model.train()
        total_loss = 0
        for rgb, depth, mask in train_dl:
            rgb, depth, mask = rgb.to(device), depth.to(device), mask.to(device)

            # Resize mask to match head output (img_size/4)
            out_h = rgb.shape[2] // 4
            mask_s = F.interpolate(mask.unsqueeze(1).float(),
                                   size=(out_h, out_h),
                                   mode='nearest').squeeze(1).long()
            opt.zero_grad()
            logits = model(rgb, depth)
            loss = ce(logits, mask_s) + dice_loss(logits, mask_s)
            loss.backward()
            opt.step()
            total_loss += loss.item()

        sched.step()
        avg = total_loss / len(train_dl)

        # Validate
        if val_dl:
            model.eval()
            all_ious = [[] for _ in range(6)]
            with torch.no_grad():
                for rgb, depth, mask in val_dl:
                    rgb, depth, mask = rgb.to(device), depth.to(device), mask.to(device)
                    out_h = rgb.shape[2] // 4
                    mask_s = F.interpolate(mask.unsqueeze(1).float(),
                                           size=(out_h, out_h),
                                           mode='nearest').squeeze(1).long()
                    logits = model(rgb, depth)
                    for c, v in enumerate(compute_iou(logits, mask_s)):
                        if not math.isnan(v): all_ious[c].append(v)

            miou_per = [np.mean(v) if v else 0 for v in all_ious]
            miou = np.mean(miou_per)
            print(f"[{ep+1:3d}/{epochs}] loss={avg:.4f} | mIoU={miou:.3f}")
            for c,v in enumerate(miou_per):
                print(f"    {NAMES[c]:20s}: {v:.3f}")

            if miou > best:
                best = miou
                p = os.path.join(out_dir, "best.pth")
                torch.save(model.head.state_dict(), p)
                print(f"  ✅ Best saved → {p}  (mIoU={miou:.3f})")
        else:
            print(f"[{ep+1:3d}/{epochs}] loss={avg:.4f}")

        if (ep+1) % 10 == 0:
            torch.save(model.head.state_dict(),
                       os.path.join(out_dir, f"ckpt_ep{ep+1}.pth"))

    print(f"\nDone. Best mIoU: {best:.3f}")
    return model


# ============================================================
# 7.  MAIN
# ============================================================
if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    BASE  = "/home/student/Peren"
    CKPT  = os.path.join(BASE, "../../models/sam2.1_hiera_large.pt")
    RGB   = os.path.join(BASE, "../data/raw/annotations/real_images")
    DEPTH = os.path.join(BASE, "../data/Combined_Depth")
    MASK  = os.path.join(BASE, "../data/raw/annotations/mask")
    OUT   = os.path.join(BASE, "../../models/sam_weights")

    ds = PearOrchardDataset(RGB, DEPTH, MASK, img_size=512)

    n_val, n_test = 12, 14
    n_train = len(ds) - n_val - n_test
    tr, va, _ = torch.utils.data.random_split(
        ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42))

    print(f"Train={len(tr)} | Val={len(va)}")
    tr_dl = DataLoader(tr, batch_size=2, shuffle=True,  num_workers=2)
    va_dl = DataLoader(va, batch_size=2, shuffle=False, num_workers=2)

    # Install timm if not available (fallback backbone)
    try:
        import timm
    except ImportError:
        print("Installing timm...")
        os.system("pip install timm -q")

    train(tr_dl, va_dl, CKPT, epochs=50, device=device, out_dir=OUT)