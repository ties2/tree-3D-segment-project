"""
cvat_to_masks.py
================
Converts CVAT XML annotations to PNG segmentation masks.

Each pixel in the output mask = class index (0-5):
    0 = background
    1 = main_stem
    2 = branch
    3 = wooden_pole
    4 = concrete_pole
    5 = wire

Usage:
    python RGB_Depth/cvat_to_masks.py \
        --xml /home/student/Peren/data/raw/annotations/annotations.xml \
        --images /home/student/Peren/data/raw/annotations/real_images \
        --output /home/student/Paren/data/raw/annotations/mask/

    # Check result visually
    python RGB+Depth/cvat_to_masks.py \
        --xml /path/to/annotations.xml \
        --images /path/to/original/images/ \
        --output /home/student/Paren/data/raw/annotations/ \
        --preview
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

try:
    from PIL import Image, ImageDraw
except ImportError:
    print("ERROR: pip install pillow")
    sys.exit(1)


# ── Class mapping ──
# CHANGE THESE to match your CVAT label names exactly!
# Keys = label name in CVAT (case-sensitive)
# Values = class index in mask
# ==========================================
# LABEL TO ID MAPPING
# (Strictly aligned with the PyTorch training script)
# ==========================================
LABEL_MAP = {
    # Class 0: Background
    "background": 0,
    "Background": 0,
    "bg": 0,

    # Class 1: Branch_v2
    "branch": 1,
    "Branch_v2": 1,
    "branches": 1,

    # Class 2: Wire
    "wire": 2,
    "Wire": 2,

    # Class 3: Concrete Pole
    "concrete_pole": 3,
    "Concrete pole": 3,
    "Concrete Pole": 3,
    "concrete pole": 3,

    # Class 4: Support Wooden Pole
    "support wooden pole": 4,
    "wooden_pole": 4,
    "Wooden pole": 4,
    "Wooden Pole": 4,
    "wooden pole": 4,
    "wood_pole": 4,

    # Class 5: Main Stem / Trunk
    "main_stem": 5,
    "Main stem": 5,
    "Main Stem": 5,
    "main stem": 5,
    "trunk": 5,
    "Trunk": 5,
    "stem": 5,
}

# PREVIEW COLORS (RGB format)
# Keys updated to match the PyTorch class IDs
PREVIEW_COLORS = {
    0: (30, 30, 30),       # background -> dark
    1: (40, 200, 40),      # branch -> green
    2: (230, 230, 40),     # wire -> yellow
    3: (130, 130, 130),    # concrete_pole -> gray
    4: (200, 150, 50),     # support_wooden_pole -> brown
    5: (220, 40, 40),      # main_stem -> red
}


def parse_cvat_xml(xml_path):
    """
    Parse CVAT XML and extract annotations per image.

    Supports:
        - <polygon> (most common for segmentation)
        - <polyline> (drawn as thick lines)
        - <box> (bounding boxes filled as rectangles)
        - <mask> (RLE encoded masks, CVAT 2.x)

    Returns:
        list of dict: [{
            'name': 'image_name.png',
            'width': int,
            'height': int,
            'annotations': [{'label': str, 'type': str, 'points': [...]}]
        }]
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    images = []

    # Find all <image> elements (CVAT for Images format)
    for img_elem in root.findall('.//image'):
        img_data = {
            'name': img_elem.get('name', ''),
            'width': int(img_elem.get('width', 0)),
            'height': int(img_elem.get('height', 0)),
            'annotations': [],
        }

        # Parse polygons
        for poly in img_elem.findall('polygon'):
            label = poly.get('label', '')
            points_str = poly.get('points', '')
            points = parse_points(points_str)
            if points and label:
                img_data['annotations'].append({
                    'label': label,
                    'type': 'polygon',
                    'points': points,
                })

        # Parse polylines (treat as thick lines)
        for pline in img_elem.findall('polyline'):
            label = pline.get('label', '')
            points_str = pline.get('points', '')
            points = parse_points(points_str)
            if points and label:
                img_data['annotations'].append({
                    'label': label,
                    'type': 'polyline',
                    'points': points,
                })

        # Parse boxes
        for box in img_elem.findall('box'):
            label = box.get('label', '')
            xtl = float(box.get('xtl', 0))
            ytl = float(box.get('ytl', 0))
            xbr = float(box.get('xbr', 0))
            ybr = float(box.get('ybr', 0))
            if label:
                img_data['annotations'].append({
                    'label': label,
                    'type': 'box',
                    'points': [(xtl, ytl), (xbr, ytl), (xbr, ybr), (xtl, ybr)],
                })

        if img_data['annotations']:
            images.append(img_data)

    # Also try CVAT for Video format (annotations > track > shape)
    if not images:
        for track in root.findall('.//track'):
            label = track.get('label', '')
            for shape in track.findall('.//polygon') + track.findall('.//polyline'):
                frame = int(shape.get('frame', 0))
                points_str = shape.get('points', '')
                points = parse_points(points_str)
                # This format needs frame-to-image mapping
                # For now, skip (most users export "CVAT for Images")

    return images


def parse_points(points_str):
    """Parse CVAT points string 'x1,y1;x2,y2;...' into list of (x,y) tuples."""
    if not points_str:
        return []
    points = []
    for pair in points_str.split(';'):
        pair = pair.strip()
        if ',' in pair:
            try:
                x, y = pair.split(',')
                points.append((float(x), float(y)))
            except ValueError:
                continue
    return points


def create_mask(img_data, label_map):
    """
    Create a segmentation mask from CVAT annotations.

    Returns:
        mask: numpy array (H, W) with class indices
    """
    w = img_data['width']
    h = img_data['height']

    if w == 0 or h == 0:
        return None

    mask = np.zeros((h, w), dtype=np.uint8)  # 0 = background
    mask_img = Image.fromarray(mask)
    draw = ImageDraw.Draw(mask_img)

    # Draw annotations (order matters: later annotations overwrite earlier ones)
    for ann in img_data['annotations']:
        label = ann['label']
        cls_id = label_map.get(label, None)

        if cls_id is None:
            print(f"    WARNING: Unknown label '{label}' — skipping. Add it to LABEL_MAP.")
            continue

        points = ann['points']
        if not points:
            continue

        if ann['type'] in ('polygon', 'box'):
            # Fill polygon
            flat_points = [(int(x), int(y)) for x, y in points]
            draw.polygon(flat_points, fill=cls_id)

        elif ann['type'] == 'polyline':
            # Draw thick line (width=5 pixels for thin structures like wires)
            flat_points = [(int(x), int(y)) for x, y in points]
            width = 3 if label.lower() == 'wire' else 8
            draw.line(flat_points, fill=cls_id, width=width)

    return np.array(mask_img)


def create_preview(rgb_path, mask, preview_path, colors=PREVIEW_COLORS):
    """Create a side-by-side preview: original + colored mask overlay."""
    if not os.path.exists(rgb_path):
        return

    rgb = Image.open(rgb_path).convert("RGB")
    rgb = rgb.resize((mask.shape[1], mask.shape[0]), Image.BILINEAR)
    rgb_arr = np.array(rgb)

    # Create colored mask
    color_mask = np.zeros_like(rgb_arr)
    for cls_id, color in colors.items():
        m = mask == cls_id
        color_mask[m] = color

    # Blend: 60% original + 40% mask
    blend = (rgb_arr * 0.6 + color_mask * 0.4).astype(np.uint8)

    # Side by side
    combined = np.concatenate([rgb_arr, blend], axis=1)
    Image.fromarray(combined).save(preview_path)


def main():
    parser = argparse.ArgumentParser(description="Convert CVAT XML to PNG masks")
    parser.add_argument("--xml", required=True, help="Path to CVAT annotations.xml")
    parser.add_argument("--images", required=True, help="Directory with original RGB images")
    parser.add_argument("--output", required=True, help="Output directory for mask PNGs")
    parser.add_argument("--preview", action="store_true", help="Generate visual previews")

    args = parser.parse_args()

    print("=" * 50)
    print("  CVAT XML → Segmentation Masks")
    print("=" * 50)

    # Parse XML
    print(f"\n  Parsing: {args.xml}")
    images = parse_cvat_xml(args.xml)
    print(f"  Found {len(images)} annotated images")

    if not images:
        print("\n  ERROR: No annotations found in XML!")
        print("  Make sure you exported from CVAT as 'CVAT for Images 1.1'")
        print("  (Not 'COCO', not 'Pascal VOC', not 'CVAT for Video')")
        return

    # Show detected labels
    all_labels = set()
    for img in images:
        for ann in img['annotations']:
            all_labels.add(ann['label'])
    print(f"  Labels found in XML: {sorted(all_labels)}")

    unknown = [l for l in all_labels if l not in LABEL_MAP]
    if unknown:
        print(f"\n  WARNING: Unknown labels: {unknown}")
        print(f"  Add them to LABEL_MAP in this script!")
        print(f"  Current known labels: {list(set(LABEL_MAP.keys()))}")

    # Create masks
    os.makedirs(args.output, exist_ok=True)
    if args.preview:
        preview_dir = os.path.join(args.output, "previews")
        os.makedirs(preview_dir, exist_ok=True)

    created = 0
    for img_data in images:
        name = img_data['name']
        basename = os.path.splitext(name)[0]

        mask = create_mask(img_data, LABEL_MAP)
        if mask is None:
            print(f"    SKIP: {name} (no dimensions)")
            continue

        # Save mask
        mask_path = os.path.join(args.output, f"{basename}.png")
        Image.fromarray(mask).save(mask_path)

        # Count classes
        unique, counts = np.unique(mask, return_counts=True)
        cls_info = ", ".join(f"{u}:{c}" for u, c in zip(unique, counts))

        print(f"    {name} → {mask_path} (classes: {cls_info})")
        created += 1

        # Preview
        if args.preview:
            rgb_path = os.path.join(args.images, name)
            preview_path = os.path.join(preview_dir, f"{basename}_preview.png")
            create_preview(rgb_path, mask, preview_path)

    print(f"\n  Created {created} mask files in {args.output}")
    if args.preview:
        print(f"  Previews in {args.output}/previews/")

    print(f"\n  Next: run prepare_dataset.py to create training splits")


if __name__ == "__main__":
    main()