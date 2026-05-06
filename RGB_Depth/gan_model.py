import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ==========================================
# 1. GENERATOR (U-Net)
# ==========================================
class GeneratorUNet(nn.Module):
    """
    Takes a 4-channel RGB-D image and generates a 6-channel segmentation mask (logits).
    """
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


# ==========================================
# 2. DISCRIMINATOR (PatchGAN)
# ==========================================
class Discriminator(nn.Module):
    """
    Looks at a pair of (RGB-D Image, Segmentation Mask).
    Input channels = 4 (RGBD) + 6 (Classes) = 10 channels.
    """
    def __init__(self, in_channels=10):
        super().__init__()

        def discriminator_block(in_filters, out_filters, normalization=True):
            layers = [nn.Conv2d(in_filters, out_filters, 4, stride=2, padding=1)]
            if normalization:
                layers.append(nn.BatchNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *discriminator_block(in_channels, 64, normalization=False),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            *discriminator_block(256, 512),
            nn.Conv2d(512, 1, 4, padding=1, bias=False)
        )

    def forward(self, img, mask):
        x = torch.cat((img, mask), dim=1)
        return self.model(x)


# ==========================================
# 3. LOSS FUNCTIONS
# ==========================================
def dice_loss(pred_logits, target_masks, num_classes=6, smooth=1e-5):
    """
    Calculates the Multi-Class Dice Loss to help with extremely thin structures.
    """
    # Convert logits to probabilities
    pred_probs = F.softmax(pred_logits, dim=1)

    # Convert target masks to one-hot encoding
    target_one_hot = F.one_hot(target_masks, num_classes=num_classes).permute(0, 3, 1, 2).float()

    # Calculate intersection and union per class, per batch
    intersection = (pred_probs * target_one_hot).sum(dim=(2, 3))
    union = pred_probs.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))

    # Dice coefficient
    dice = (2. * intersection + smooth) / (union + smooth)

    # Return 1 - average dice score across all classes and batches
    return 1.0 - dice.mean()
def calculate_iou(pred_logits, real_masks, num_classes=6):
    """
    Calculates the Intersection over Union (IoU) for each class in the current batch.
    """
    # Find the predicted class for each pixel
    pred_masks = torch.argmax(pred_logits, dim=1)

    ious = []
    for cls in range(num_classes):
        pred_inds = (pred_masks == cls)
        target_inds = (real_masks == cls)

        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()

        if union == 0:
            # If the class isn't in the image or prediction, ignore it
            ious.append(float('nan'))
        else:
            ious.append(intersection / union)

    return ious


# ==========================================
# 4. TRAINING LOOP (RpGAN Architecture)
# ==========================================
def train_gan(dataloader: DataLoader, num_epochs: int = 50, device: str = 'cuda', output_dir: str = "."):
    generator = GeneratorUNet(in_channels=4, num_classes=6).to(device)
    discriminator = Discriminator(in_channels=10).to(device)

    criterion_GAN = nn.BCEWithLogitsLoss()

    # CLASS WEIGHTS
    class_weights = torch.tensor([
        1.0,    # 0: Background
        50.0,   # 1: branch
        100.0,  # 2: wire (absolute highest priority)
        10.0,   # 3: concrete pole
        10.0,   # 4: support wooden pole
        20.0    # 5: main_stem
    ], dtype=torch.float32).to(device)

    criterion_ce = nn.CrossEntropyLoss(weight=class_weights)

    optimizer_G = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    lambda_pixel = 100
    gamma = 10.0 # Weight for R1 Gradient Penalty

    for epoch in range(num_epochs):
        epoch_d_loss = 0.0
        epoch_g_loss = 0.0

        for i, (imgs, real_masks) in enumerate(dataloader):

            imgs = imgs.to(device)
            real_masks = real_masks.to(device).long()
            real_masks_onehot = F.one_hot(real_masks, num_classes=6).permute(0, 3, 1, 2).float()

            # ==========================================
            #  Train Discriminator
            # ==========================================
            optimizer_D.zero_grad()

            imgs.requires_grad_(True)
            real_masks_onehot.requires_grad_(True)

            pred_real = discriminator(imgs, real_masks_onehot)

            fake_masks_logits = generator(imgs)
            fake_masks_prob = F.softmax(fake_masks_logits, dim=1)
            pred_fake = discriminator(imgs, fake_masks_prob.detach())

            # RELATIVISTIC LOSS
            loss_D_relativistic = criterion_GAN(pred_real - pred_fake, torch.ones_like(pred_real))

            # R1 GRADIENT PENALTY
            grad_outputs = torch.ones_like(pred_real)
            gradients = torch.autograd.grad(
                outputs=pred_real,
                inputs=[imgs, real_masks_onehot],
                grad_outputs=grad_outputs,
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )

            grad_img_sq = gradients[0].pow(2).view(gradients[0].shape[0], -1).sum(1)
            grad_mask_sq = gradients[1].pow(2).view(gradients[1].shape[0], -1).sum(1)
            r1_penalty = (grad_img_sq + grad_mask_sq).mean()

            loss_D = loss_D_relativistic + (gamma / 2.0) * r1_penalty
            loss_D.backward()
            optimizer_D.step()

            # --- NEW: Calculate and store IoU for this batch ---
            with torch.no_grad(): # Don't track gradients for metrics
                batch_ious = calculate_iou(fake_masks_logits, real_masks, num_classes=6)

            # (Optional) Print IoU every 10 batches to monitor it live
            if i % 10 == 0:
                wire_iou = batch_ious[2] if not np.isnan(batch_ious[2]) else 0.0
                stem_iou = batch_ious[5] if not np.isnan(batch_ious[5]) else 0.0
                print(f"   Batch {i} -> Wire IoU: {wire_iou:.4f} | Stem IoU: {stem_iou:.4f}")

            # ==========================================
            #  Train Generator
            # ==========================================
            optimizer_G.zero_grad()

            pred_fake_for_G = discriminator(imgs, fake_masks_prob)
            pred_real_detached = pred_real.detach()

            loss_G_GAN = criterion_GAN(pred_fake_for_G - pred_real_detached, torch.ones_like(pred_fake_for_G))

            # COMBINED PIXEL LOSS: Weighted Cross Entropy + Dice Loss
            loss_G_ce = criterion_ce(fake_masks_logits, real_masks)
            loss_G_dice = dice_loss(fake_masks_logits, real_masks, num_classes=6)

            loss_G_pixel_total = loss_G_ce + loss_G_dice

            loss_G = loss_G_GAN + (lambda_pixel * loss_G_pixel_total)
            loss_G.backward()
            optimizer_G.step()

            epoch_d_loss += loss_D.item()
            epoch_g_loss += loss_G.item()

        # Print progress with average loss per batch
        avg_d_loss = epoch_d_loss / len(dataloader)
        avg_g_loss = epoch_g_loss / len(dataloader)
        print(f"[Epoch {epoch}/{num_epochs}] [D loss: {avg_d_loss:.4f}] [G loss: {avg_g_loss:.4f}]")

        # Save model more frequently towards the end of training
        if epoch >= 30 and epoch % 5 == 0:
            save_path = os.path.join(output_dir, f"generator_epoch_{epoch}.pth")
            torch.save(generator.state_dict(), save_path)
            print(f"Model saved successfully to: {save_path}")
        elif epoch == num_epochs - 1:
            save_path = os.path.join(output_dir, f"generator_epoch_{epoch}.pth")
            torch.save(generator.state_dict(), save_path)
            print(f"Final Model saved successfully to: {save_path}")


# ==========================================
# 5. DATASET (Real Data Loader)
# ==========================================
class RealTreeDataset(Dataset):
    def __init__(self, rgb_dir, depth_dir, mask_dir, img_size=512):
        self.rgb_dir = rgb_dir
        self.depth_dir = depth_dir
        self.mask_dir = mask_dir
        self.img_size = img_size

        self.image_names = [f for f in sorted(os.listdir(rgb_dir)) if f.endswith('.png')]

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]

        # 1. Load RGB
        rgb_path = os.path.join(self.rgb_dir, img_name)
        rgb = cv2.imread(rgb_path)
        if rgb is None: raise FileNotFoundError(f"Missing RGB: {rgb_path}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_size, self.img_size))
        rgb = rgb.astype(np.float32) / 255.0

        # 2. Load Depth
        depth_filename = "depth_" + img_name.replace("_left_", "_")
        depth_path = os.path.join(self.depth_dir, depth_filename)

        depth = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)
        if depth is None: raise FileNotFoundError(f"Missing Depth: {depth_path}")
        depth = cv2.resize(depth, (self.img_size, self.img_size))
        depth = depth.astype(np.float32) / 255.0
        depth = np.expand_dims(depth, axis=-1)

        # 3. Combine RGB and Depth
        rgbd = np.concatenate([rgb, depth], axis=-1)
        rgbd = np.transpose(rgbd, (2, 0, 1))
        rgbd_tensor = torch.tensor(rgbd, dtype=torch.float32)

        # 4. Load Mask
        mask_path = os.path.join(self.mask_dir, img_name)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None: raise FileNotFoundError(f"Missing Mask: {mask_path}")

        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        mask = np.clip(mask, 0, 5)
        mask_tensor = torch.tensor(mask, dtype=torch.long)

        return rgbd_tensor, mask_tensor


# ==========================================
# 6. EXECUTION BLOCK
# ==========================================
if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Training will be performed on device: {device}")

    BASE_DIR = "/home/student/Peren"
    RGB_DIR = os.path.join(BASE_DIR, "data/raw/annotations/real_images")
    DEPTH_DIR = os.path.join(BASE_DIR, "data/Combined_Depth")
    MASK_DIR = os.path.join(BASE_DIR, "data/raw/annotations/mask")

    OUTPUT_MODEL_DIR = os.path.join(BASE_DIR, "models/gan_weights")
    os.makedirs(OUTPUT_MODEL_DIR, exist_ok=True)

    print("Preparing Real Dataset...")
    dataset = RealTreeDataset(rgb_dir=RGB_DIR, depth_dir=DEPTH_DIR, mask_dir=MASK_DIR, img_size=512)
    print(f"Successfully found {len(dataset)} image pairs.")

    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)

    print(f"Starting Weighted RpGAN training with CE + Dice Loss (Saving to {OUTPUT_MODEL_DIR})...")

    train_gan(dataloader, num_epochs=50, device=device, output_dir=OUTPUT_MODEL_DIR)