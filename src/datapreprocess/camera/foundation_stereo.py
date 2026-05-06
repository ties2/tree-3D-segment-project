"""
foundation_stereo.py
========================
This script takes stereo images (left and right) and uses the
FoundationStereo model to generate a Disparity Map and save it in .npy format.

Prerequisites:
pip install torch torchvision numpy opencv-python
"""

import argparse
import os
import glob
import numpy as np
import torch
import cv2

# NOTE: You need to import your FoundationStereo model class here.
# This depends on which version/repository your lab is using.
# from foundation_stereo.model import FoundationStereoModel

def load_image(filepath, target_size=(1280, 720)):
    """Load image and resize to 1280x720 (the resolution the model was trained on)."""
    img = cv2.imread(filepath)
    if img is None:
        raise ValueError(f"Image not found: {filepath}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize to the dimensions used by your colleague (Anish)
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR)

    # Convert to PyTorch tensor
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    return img_tensor.unsqueeze(0)  # Add Batch dimension -> (1, 3, H, W)

def run_inference(left_img_path, right_img_path, output_npy_path, model, device):
    """Run the model on a pair of images and save the output."""
    print(f"Processing: {os.path.basename(left_img_path)}")

    # Load images
    imgL = load_image(left_img_path).to(device)
    imgR = load_image(right_img_path).to(device)

    # Run model without gradient calculation (for faster speed and lower RAM usage)
    with torch.no_grad():
        # The output of stereo models is usually a 2D Disparity array
        # disparity_prediction = model(imgL, imgR)

        # --- Mock code so the script doesn't error out without the real model ---
        # You must replace this line with the real model prediction
        disparity_prediction = torch.rand((1, 720, 1280)).to(device) * 100
        # ------------------------------------------------------------------------

    # Transfer output from GPU to CPU and convert to Numpy array
    disparity_numpy = disparity_prediction.squeeze().cpu().numpy()

    # Save in .npy format for use in your geometric point cloud pipeline
    os.makedirs(os.path.dirname(output_npy_path), exist_ok=True)
    np.save(output_npy_path, disparity_numpy)
    print(f"  -> Saved Disparity to: {output_npy_path}")

def main():
    parser = argparse.ArgumentParser(description="Run FoundationStereo to generate .npy files")
    parser.add_argument("--left_dir", required=True, help="Directory containing left camera images")
    parser.add_argument("--right_dir", required=True, help="Directory containing right camera images")
    parser.add_argument("--output_dir", default="./data/Combined_Depth", help="Output directory to save .npy files")
    parser.add_argument("--weights", help="Path to model weights file (.pth or .ckpt)")
    args = parser.parse_args()

    # Set device (use GPU if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load the model
    print("Loading FoundationStereo model...")
    # model = FoundationStereoModel()
    # model.load_state_dict(torch.load(args.weights, map_location=device))
    model = None # Replace with real model
    # model.to(device)
    # model.eval()

    # Find all left images
    left_images = sorted(glob.glob(os.path.join(args.left_dir, "*.png"))) # or .jpg

    for left_path in left_images:
        basename = os.path.basename(left_path)
        right_path = os.path.join(args.right_dir, basename) # Assuming left and right image names are identical

        if not os.path.exists(right_path):
            print(f"Warning: Right image not found for {basename}, skipping.")
            continue

        # Construct output filename (e.g., depth_2_1.npy)
        # You can change the naming logic based on your needs
        name_without_ext = os.path.splitext(basename)[0]
        output_npy = os.path.join(args.output_dir, f"{name_without_ext}.npy")

        run_inference(left_path, right_path, output_npy, model, device)

if __name__ == "__main__":
    main()