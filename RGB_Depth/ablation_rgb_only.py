import sys, os, json, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import glob
import torchvision.transforms.functional as TF
import random

# Simple dataset - RGB only (3 channels)
class RGBOnlyDataset(Dataset):
    def __init__(self, data_dir, split="train", img_size=512, augment=True):
        self.data_dir = os.path.join(data_dir, split)
        self.img_size = img_size
        self.augment = augment and split == "train"
        self.rgb_files = sorted(glob.glob(os.path.join(self.data_dir, "rgb", "*.png")))
        self.mask_dir = os.path.join(self.data_dir, "masks")
        print(f"  [{split}] {len(self.rgb_files)} samples (RGB only)")

    def __len__(self):
        return len(self.rgb_files)

    def __getitem__(self, idx):
        rgb = Image.open(self.rgb_files[idx]).convert("RGB")
        rgb = rgb.resize((self.img_size, self.img_size))
        rgb_t = TF.to_tensor(rgb)

        name = os.path.splitext(os.path.basename(self.rgb_files[idx]))[0]
        mask_path = os.path.join(self.mask_dir, f"{name}.png")
        if os.path.exists(mask_path):
            mask = np.array(Image.open(mask_path).resize((self.img_size, self.img_size), Image.NEAREST))
        else:
            mask = np.zeros((self.img_size, self.img_size))
        mask = torch.from_numpy(np.clip(mask, 0, 2)).long()

        if self.augment and random.random() > 0.5:
            rgb_t = TF.hflip(rgb_t)
            mask = TF.hflip(mask.unsqueeze(0)).squeeze(0)
        return rgb_t, mask

def compute_miou(preds, targets, nc=3):
    ious = []
    for c in range(nc):
        inter = ((preds==c)&(targets==c)).sum().item()
        union = ((preds==c)|(targets==c)).sum().item()
        if union > 0: ious.append(inter/union)
    return np.mean(ious) if ious else 0.0

# Model: same UNet++ but 3 channels
try:
    import segmentation_models_pytorch as smp
    model = smp.UnetPlusPlus(encoder_name="resnet50", encoder_weights="imagenet", in_channels=3, classes=3)
    print("  Model: UNet++ ResNet50 (3-ch RGB only)")
except:
    from torchvision.models.segmentation import deeplabv3_resnet50
    model = deeplabv3_resnet50(weights="DeepLabV3_ResNet50_Weights.DEFAULT", num_classes=3)
    print("  Model: DeepLabV3+ ResNet50 (3-ch RGB only)")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

ds_dir = "./data/rgbd_dataset"
train_ds = RGBOnlyDataset(ds_dir, "train", augment=True)
val_ds = RGBOnlyDataset(ds_dir, "val", augment=False)
test_ds = RGBOnlyDataset(ds_dir, "test", augment=False)

train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=4)
test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=4)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=150)

print(f"\n  Training RGB-only baseline (150 epochs)...\n")
best_miou = 0
for epoch in range(1, 151):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        if isinstance(out, dict): out = out["out"]
        if out.shape[2:] != y.shape[1:]:
            out = nn.functional.interpolate(out, size=y.shape[1:], mode="bilinear")
        loss = criterion(out, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    scheduler.step()

    if epoch % 10 == 0 or epoch == 150:
        model.eval()
        all_p, all_t = [], []
        with torch.no_grad():
            for x, y in val_loader:
                out = model(x.to(device))
                if isinstance(out, dict): out = out["out"]
                if out.shape[2:] != y.shape[1:]:
                    out = nn.functional.interpolate(out, size=y.shape[1:], mode="bilinear")
                all_p.append(out.argmax(1).cpu())
                all_t.append(y)
        miou = compute_miou(torch.cat(all_p), torch.cat(all_t))
        marker = " ***" if miou > best_miou else ""
        if miou > best_miou:
            best_miou = miou
            torch.save(model.state_dict(), "models/rgb_only_best.pth")
        print(f"  Epoch {epoch:>3}: val mIoU = {miou:.4f}{marker}")

# Final test
print(f"\n  === TEST SET (RGB only) ===")
model.load_state_dict(torch.load("models/rgb_only_best.pth", weights_only=True))
model.eval()
all_p, all_t = [], []
with torch.no_grad():
    for x, y in test_loader:
        out = model(x.to(device))
        if isinstance(out, dict): out = out["out"]
        if out.shape[2:] != y.shape[1:]:
            out = nn.functional.interpolate(out, size=y.shape[1:], mode="bilinear")
        all_p.append(out.argmax(1).cpu())
        all_t.append(y)
all_p, all_t = torch.cat(all_p).numpy(), torch.cat(all_t).numpy()
names = ["background", "support_wooden", "wire"]
print(f"  {'Class':<20} {'IoU':>8} {'Precision':>10} {'Recall':>8}")
print(f"  {'-'*50}")
ious = []
for c in range(3):
    tp = ((all_p==c)&(all_t==c)).sum()
    fp = ((all_p==c)&(all_t!=c)).sum()
    fn = ((all_p!=c)&(all_t==c)).sum()
    iou = tp/max(tp+fp+fn,1)
    prec = tp/max(tp+fp,1)
    rec = tp/max(tp+fn,1)
    ious.append(iou)
    print(f"  {names[c]:<20} {iou:>8.3f} {prec:>10.3f} {rec:>8.3f}")
print(f"  {'-'*50}")
print(f"  {'mIoU':<20} {np.mean(ious):>8.3f}")
print(f"\n  Compare with RGBD result: mIoU = 0.551")