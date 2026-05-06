"""
Auto-Labeling using SAM and Depth Maps
======================================
This script reads the depth map to locate the tree, samples points
from the tree area, and feeds them as prompts to the Segment Anything Model (SAM)
to extract highly accurate branch masks automatically.
"""

import cv2
import numpy as np
import torch
import os
import glob
from segment_anything import sam_model_registry, SamPredictor

def main():
    # Define file paths
    rgb_dir = "../../src/data/Combined_Depth"  # Directory containing raw left camera images
    depth_dir = "../../src/data/Combined_Depth"  # Directory containing .npy depth maps
    output_dir = "./output/sam_masks"    # Directory to save the generated masks
    os.makedirs(output_dir, exist_ok=True)

    # SAM Model Configuration
    sam_checkpoint = "./sam_vit_h_4b8939.pth" # Path to the downloaded weights
    model_type = "vit_h"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading SAM model on {device}...")
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)
    predictor = SamPredictor(sam)

    # Find all RGB images
    image_paths = sorted(glob.glob(os.path.join(rgb_dir, "*.png"))) # Change to .jpg if needed

    for img_path in image_paths:
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        depth_path = os.path.join(depth_dir, f"{base_name}.npy") # Assuming names match

        if not os.path.exists(depth_path):
            continue

        print(f"Processing {base_name}...")

        # 1. Load image and depth map
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        depth = np.load(depth_path)

        # 2. Filter depth map (Identify tree pixels between 0.5m and 3.5m)
        tree_mask = (depth > 0.5) & (depth < 3.5)

        # Get (y, x) coordinates of the tree pixels
        y_indices, x_indices = np.where(tree_mask)

        if len(y_indices) < 10:
            print("  Warning: No tree found within the specified depth range!")
            continue

        # 3. Randomly sample 10 points from the tree to use as prompts for SAM
        # Providing multiple points ensures SAM segments the entire branch network
        sample_indices = np.random.choice(len(y_indices), size=10, replace=False)
        input_points = np.column_stack((x_indices[sample_indices], y_indices[sample_indices]))

        # Label '1' indicates these points belong to the foreground (the tree)
        input_labels = np.ones(10)

        # 4. Run SAM Prediction
        predictor.set_image(image)
        masks, scores, logits = predictor.predict(
            point_coords=input_points,
            point_labels=input_labels,
            multimask_output=False # We want a single, unified mask
        )

        # 5. Save the resulting mask as a binary image (Black & White)
        final_mask = (masks[0] * 255).astype(np.uint8)
        out_path = os.path.join(output_dir, f"{base_name}_mask.png")
        cv2.imwrite(out_path, final_mask)
        print(f"  -> Successfully saved mask to: {out_path}")

if __name__ == "__main__":
    main()