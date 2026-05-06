"""
3D Segmentation to 2D Reprojection Overlay
==========================================
This script takes the 3D segmentation point clouds (e.g., 2_left_10_3d.ply)
and projects them onto the original 2D images (depth_2_10.png) for visual comparison.
"""

import cv2
import numpy as np
import open3d as o3d
import os
import glob
###### log #################
import sys, os
sys.path.insert(0, os.environ.get("PEREN_ROOT", os.path.dirname(__file__)))
from config_loader import load_config, get_logger, resolve_path

cfg = load_config("config/config.yaml", dataset="hops")
log = get_logger("reproject_overlay")  # → logs to logs/skeletonize.log
log.info("Starting reproject_overlay...")

def main():
    # Directories
    rgb_dir = "./data/Combined_Depth"          # Where your original .png images are
    ply_dir = "./output/3d_segmentation"       # Your new 3D segmentation folder
    output_dir = "./output/overlay_segmentation" # Folder for the final mixed images
    os.makedirs(output_dir, exist_ok=True)

    # Camera Calibration Intrinsics
    fx = 1450.8
    fy = 1450.8
    cx = 640.0
    cy = 360.0

    # Find all 3D PLY files in your new folder
    ply_files = sorted(glob.glob(os.path.join(ply_dir, "*_3d.ply")))

    if not ply_files:
        print(f"No *_3d.ply files found in {ply_dir}. Please check the path.")
        return

    for ply_path in ply_files:
        # 1. Extract name: e.g., '2_left_10_3d.ply' -> '2_left_10'
        base_name = os.path.basename(ply_path).replace("_3d.ply", "")

        # 2. Translate the name to match the original image.
        # It converts '2_left_10' into 'depth_2_10.png'
        parts = base_name.split('_')
        if len(parts) >= 3 and parts[1] == 'left':
            img_name = f"depth_{parts[0]}_{parts[2]}.png"
        else:
            img_name = f"{base_name}.png" # Fallback just in case

        img_path = os.path.join(rgb_dir, img_name)

        if not os.path.exists(img_path):
            print(f"Original image not found for {base_name} (looked for {img_name}), skipping.")
            continue

        print(f"Overlaying {base_name} onto {img_name}...")

        # 3. Load the 2D image and the 3D point cloud
        img = cv2.imread(img_path)
        pcd = o3d.io.read_point_cloud(ply_path)

        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors)

        if len(points) == 0:
            print(f"  Warning: Point cloud for {base_name} is empty.")
            continue

        # 4. Project 3D space to 2D pixels
        for i in range(len(points)):
            X, Y, Z = points[i]

            if Z <= 0: # Ignore points behind the camera
                continue

            u = int((X * fx / Z) + cx)
            v = int((Y * fy / Z) + cy)

            # 5. Draw the point if it is inside the image frame
            if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                # If the 3D segmentation file has colors, use them
                if len(colors) > i:
                    bgr_color = (int(colors[i][2]*255), int(colors[i][1]*255), int(colors[i][0]*255))
                else:
                    # If it doesn't have colors, default to drawing it in RED
                    bgr_color = (0, 0, 255)

                cv2.circle(img, (u, v), radius=2, color=bgr_color, thickness=-1)

        # Save the overlaid image
        out_path = os.path.join(output_dir, f"{base_name}_overlay.jpg")
        cv2.imwrite(out_path, img)
        print(f"  -> Saved to: {out_path}")

if __name__ == "__main__":
    main()