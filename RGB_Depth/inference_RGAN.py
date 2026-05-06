import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ==========================================
# 1. GENERATOR (Must be identical to training file)
# ==========================================
class GeneratorUNet(nn.Module):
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
# 2. COLOR MAP (For coloring the output mask)
# ==========================================
# Since you have 6 classes, we define 6 distinct colors.
# You can change these colors based on your actual class mappings:
COLORS = np.array([
    [0, 0, 0],       # Class 0: Background (Black)
    [139, 69, 19],   # Class 1: Tree Trunk (Brown)
    [34, 139, 34],   # Class 2: Leaves/Canopy (Green)
    [255, 0, 0],     # Class 3: Fruits/Pears (Red)
    [0, 255, 255],   # Class 4: (Cyan)
    [255, 255, 0]    # Class 5: (Yellow)
], dtype=np.uint8)

def decode_segmentation_mask(mask):
    """Takes integer classes 0-5 and converts them into an RGB image array."""
    rgb_mask = COLORS[mask]
    return rgb_mask

# ==========================================
# 3. INFERENCE FUNCTION (Main execution logic)
# ==========================================
def run_inference(image_name, model_weights_path, base_dir="/home/student/Peren"):
    device = 'cpu' if torch.cuda.is_available() else 'cpu'
    print(f"Running inference on device: {device}")

    # Initialize model and load saved weights
    model = GeneratorUNet(in_channels=4, num_classes=6).to(device)
    model.load_state_dict(torch.load(model_weights_path, map_location=device))
    model.eval() # Set model to evaluation mode (turns off Dropout and BatchNorm)

    # File paths
    rgb_path = os.path.join(base_dir, "data/raw/annotations/real_images", image_name)

    # Construct Depth filename based on the image name (same as training script)
    depth_filename = "depth_" + image_name.replace("_left_", "_")
    depth_path = os.path.join(base_dir, "data/Combined_Depth", depth_filename)

    # 1. Prepare RGB Image
    rgb = cv2.imread(rgb_path)
    if rgb is None: raise FileNotFoundError(f"RGB image not found: {rgb_path}")
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    rgb_resized = cv2.resize(rgb, (256, 256))
    rgb_tensor = rgb_resized.astype(np.float32) / 255.0

    # 2. Prepare Depth Image
    depth = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)
    if depth is None: raise FileNotFoundError(f"Depth image not found: {depth_path}")
    depth_resized = cv2.resize(depth, (256, 256))
    depth_tensor = depth_resized.astype(np.float32) / 255.0
    depth_tensor = np.expand_dims(depth_tensor, axis=-1)

    # 3. Combine into 4-Channel Input
    rgbd = np.concatenate([rgb_tensor, depth_tensor], axis=-1)
    rgbd = np.transpose(rgbd, (2, 0, 1)) # (H,W,C) -> (C,H,W)
    input_tensor = torch.tensor(rgbd).unsqueeze(0).to(device) # Add Batch=1 dimension

    # 4. Run Network Prediction
    print("Extracting features from the network...")
    with torch.no_grad(): # No gradients needed for testing (saves memory)
        logits = model(input_tensor)

        # Find the class with the highest probability for each pixel
        predicted_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

    # Convert the numerical model output into a colored image
    color_mask = decode_segmentation_mask(predicted_mask)

    # 5. Display Results
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.title("Original Image (RGB)")
    plt.imshow(rgb_resized)
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title("Depth Map")
    plt.imshow(depth_resized, cmap='plasma')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title("AI Predicted Segmentation")
    plt.imshow(color_mask)
    plt.axis('off')

    plt.tight_layout()
    # Save the result plot to the models folder so you can download and view it
    save_path = os.path.join(base_dir, "models/gan_weights", "inference_result.png")
    plt.savefig(save_path)
    print(f"Result successfully saved to:\n{save_path}")

    # If you are in an environment that supports GUI (like Jupyter), this opens the image window
    # plt.show()

# ==========================================
# EXECUTION
# ==========================================
if __name__ == '__main__':
    # The name of the image you want to test
    TEST_IMAGE_NAME = "2_left_20.png"

    # Path to the trained model weights (e.g., epoch 49, which is the final epoch)
    # If it hasn't reached the final epoch yet, you can use something like generator_epoch_10.pth
    MODEL_WEIGHTS = "/home/student/Peren/models/gan_weights/generator_epoch_49.pth"

    run_inference(image_name=TEST_IMAGE_NAME, model_weights_path=MODEL_WEIGHTS)