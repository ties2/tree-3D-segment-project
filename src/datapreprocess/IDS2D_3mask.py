import numpy as np
import cv2
import open3d as o3d
import os
import glob

# ==========================================
# 1. CONFIGURATION & PATHS
# ==========================================
IMAGE_DIR = "/data/raw/annotations/real_images"
MASK_DIR  = "/data/raw/annotations/mask"
DEPTH_DIR = "/data/Combined_Depth"
OUTPUT_DIR = "/data/output/raw_pointclouds"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 2. CAMERA INTRINSICS (CALIBRATION)
# ==========================================
# ⚠️ REPLACE THESE WITH YOUR ACTUAL IDS CAMERA PARAMETERS!
FX = 1000.0  # Focal length X
FY = 1000.0  # Focal length Y
CX = 960.0   # Principal point X
CY = 540.0   # Principal point Y

# ==========================================
# 3. PROCESSING LOOP
# ==========================================
def process_ids_dataset():
    mask_files = sorted(glob.glob(os.path.join(MASK_DIR, "*.png")))

    if not mask_files:
        print(f"❌ Error: No mask files found in {MASK_DIR}")
        return

    print(f"✅ Found {len(mask_files)} masks. Starting 2D to 3D projection...\n")

    success_count = 0

    for mask_path in mask_files:
        # Extract the base name (e.g., "2_left_10")
        basename = os.path.basename(mask_path).replace(".png", "")

        # Construct paths
        image_path = os.path.join(IMAGE_DIR, f"{basename}.png")

        # 🔧 FIXED NAMING LOGIC: "2_left_10" -> "depth_2_10.npy"
        depth_basename = basename.replace('_left_', '_')
        depth_path = os.path.join(DEPTH_DIR, f"depth_{depth_basename}.npy")

        # Check if corresponding files exist
        if not os.path.exists(image_path):
            print(f"⚠️ [SKIP] Image not found for mask: {basename}")
            continue
        if not os.path.exists(depth_path):
            print(f"⚠️ [SKIP] Depth map not found for mask: {basename} (Looked for {depth_path})")
            continue

        # --- Read Data ---
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ [ERROR] Failed to read image: {image_path}")
            continue

        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0

        # --- 🔧 اصلاح ۱: خواندن ایمن ماسک (چه 0/255 باشد چه 0/1) ---
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 0) # هر پیکسلی که کاملاً سیاه (0) نیست را به عنوان درخت در نظر بگیر

        try:
            depth = np.load(depth_path)
        except Exception as e:
            print(f"❌ [ERROR] Failed to load depth map {depth_path}: {e}")
            continue

        # Resize mask/depth to match image dimensions if they differ
        H, W = image.shape[:2]
        if depth.shape != (H, W):
            depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
        if mask.shape != (H, W):
            mask = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)

        # --- Reprojection (Math) ---
        v, u = np.where(mask)
        Z = depth[v, u]

        # --- چاپ اطلاعات دیباگ برای فهمیدن مشکل ---
        if len(Z) == 0:
            print(f"⚠️ [DEBUG] {basename}: ماسک کاملاً خالی است! (هیچ پیکسلی با مقدار > 0 پیدا نشد)")
            continue

        # --- 🔧 اصلاح ۲: پذیرش عمق‌های منفی و حذف صفرهای مطلق ---
        valid_depth = (np.abs(Z) > 0.01) & np.isfinite(Z)

        v_valid = v[valid_depth]
        u_valid = u[valid_depth]
        Z_valid = Z[valid_depth]

        if len(Z_valid) < 100:
            print(f"⚠️ [WARNING] {basename}: نقاط عمق کافی نیست.")
            print(f"    -> کل پیکسل‌های ماسک: {len(Z)}")
            print(f"    -> حداقل عمق: {np.nanmin(Z):.2f} | حداکثر عمق: {np.nanmax(Z):.2f} | تعداد NaN: {np.isnan(Z).sum()}")
            continue


        # Convert 2D pixels to 3D coordinates using Camera Intrinsics
        X = (u_valid - CX) * Z_valid / FX
        Y = (v_valid - CY) * Z_valid / FY

        # --- Build Point Cloud ---
        points = np.stack((X, Y, Z_valid), axis=-1)
        colors = image[v_valid, u_valid]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        # --- Save Output ---
        save_path = os.path.join(OUTPUT_DIR, f"{basename}_3d.ply")
        o3d.io.write_point_cloud(save_path, pcd)

        print(f" Projected {basename} -> Saved {len(points)} points to {save_path}")
        success_count += 1

    print(f"\n🎉 Finished! Successfully created {success_count} 3D point clouds.")

if __name__ == "__main__":
    process_ids_dataset()