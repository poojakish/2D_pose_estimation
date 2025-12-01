#!/usr/bin/env python3
"""
overlay_gt_nofilter.py

Overlay GT skeletons (31 keypoints) on images WITHOUT ANY FILTERING.
Draws ALL keypoints and skeleton edges exactly as they appear in the JSON.

Usage:
  python overlay_gt_nofilter.py \
    --gt annotations_coco_filled.json \
    --images /path/to/images \
    --out_dir ./gt_nofilter_vis \
    --label both

Notes:
 - This will draw points even if their coordinates are (0,0) or the 3rd value is 0/1/2.
 - If you later want to avoid corner-dots from (0,0) placeholders, ask and I'll add an option.
"""

import os
import argparse
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from pycocotools.coco import COCO

# ======= Your 31 GT keypoint names (unchanged) =======
KP_NAMES_GT = [
 "ankle_l","ankle_r","asis_l","asis_r","calf_mid_l","calf_mid_r",
 "elbow_l","elbow_r","foot_l","foot_r","hip_l","hip_r",
 "knee_l","knee_lat_l","knee_lat_r","knee_med_l","knee_med_r",
 "knee_r","l1t12","mal_lat_l","mal_lat_r","mal_med_l",
 "mal_med_r","pelvis","shoulder_l","shoulder_r","t1c7",
 "thigh_mid_l","thigh_mid_r","wrist_l","wrist_r"
]
K_GT = len(KP_NAMES_GT)
KP_IDX_GT = {n:i for i,n in enumerate(KP_NAMES_GT)}

# ======= Skeleton (0-based pairs) =======
GT_SKELETON_EDGES = [
    ("pelvis","hip_l"), ("pelvis","hip_r"), ("pelvis","asis_l"), ("pelvis","asis_r"), ("pelvis","l1t12"),
    ("l1t12","t1c7"), ("t1c7","shoulder_l"), ("t1c7","shoulder_r"),
    ("shoulder_l","elbow_l"), ("elbow_l","wrist_l"),
    ("shoulder_r","elbow_r"), ("elbow_r","wrist_r"),
    ("hip_l","thigh_mid_l"), ("thigh_mid_l","knee_l"), ("knee_l","knee_lat_l"), ("knee_l","knee_med_l"),
    ("knee_l","calf_mid_l"), ("calf_mid_l","mal_lat_l"), ("calf_mid_l","mal_med_l"), ("mal_lat_l","foot_l"), ("mal_med_l","foot_l"), ("ankle_l","foot_l"),
    ("hip_r","thigh_mid_r"), ("thigh_mid_r","knee_r"), ("knee_r","knee_lat_r"), ("knee_r","knee_med_r"),
    ("knee_r","calf_mid_r"), ("calf_mid_r","mal_lat_r"), ("calf_mid_r","mal_med_r"), ("mal_lat_r","foot_r"), ("mal_med_r","foot_r"), ("ankle_r","foot_r"),
    ("asis_l","pelvis"), ("asis_r","pelvis"),
    ("shoulder_l","shoulder_r")
]
GT_SKELETON = [(KP_IDX_GT[a], KP_IDX_GT[b]) for (a,b) in GT_SKELETON_EDGES if a in KP_IDX_GT and b in KP_IDX_GT]

# ======= Drawing params =======
LINE_COLOR = (0,200,0)   # green
POINT_COLOR = (0,255,0)
FONT_COLOR = (255,255,255)
KPT_RADIUS = 4
LINE_WIDTH = 3

# ======= Drawing helpers =======
def draw_line(draw, p1, p2, color, width=3):
    draw.line((p1[0], p1[1], p2[0], p2[1]), fill=color, width=width)

def draw_circle(draw, p, r, color):
    x,y = p
    draw.ellipse((x-r, y-r, x+r, y+r), fill=color, outline=(0,0,0))

def draw_label(draw, xy, text, font=None):
    x,y = int(xy[0]), int(xy[1])
    # outline then text
    draw.text((x+1,y-9), text, fill=(0,0,0), font=font)
    draw.text((x+2,y-8), text, fill=FONT_COLOR, font=font)

# ======= Pixel scaling helper (normalised coord support) =======
def ensure_pixel_coords(flat_kps, img_w, img_h, expected_k=K_GT):
    arr = np.array(flat_kps, dtype=float).reshape(-1)
    if arr.size != expected_k * 3:
        raise RuntimeError(f"GT keypoints length mismatch: expected {expected_k*3} but got {arr.size}")
    arr = arr.reshape(expected_k, 3)
    max_xy = max(np.nanmax(np.abs(arr[:,0])), np.nanmax(np.abs(arr[:,1])))
    if max_xy <= 1.01:
        # normalize -> scale to pixels
        arr[:,0] = arr[:,0] * float(img_w)
        arr[:,1] = arr[:,1] * float(img_h)
    return arr.reshape(-1,3).tolist()

# ======= Core: draw everything without filtering =======
def draw_all_gt_on_image(img, flat_kps, label_mode="both", bbox=None):
    """
    Draws all keypoints and skeleton edges without any filtering based on the 3rd value.
    flat_kps : flattened list length 3*K_GT
    label_mode: "name","score","both","none"
    """
    draw = ImageDraw.Draw(img)
    arr = np.array(flat_kps, dtype=float).reshape(-1,3)
    W,H = img.size

    # draw skeleton edges for all pairs (no visibility check)
    for a,b in GT_SKELETON:
        if a < 0 or b < 0 or a >= arr.shape[0] or b >= arr.shape[0]:
            continue
        xa,ya = float(arr[a,0]), float(arr[a,1])
        xb,yb = float(arr[b,0]), float(arr[b,1])
        # clamp to image boundaries (so out-of-range points won't crash)
        xa = max(0,min(W-1, xa)); xb = max(0,min(W-1, xb))
        ya = max(0,min(H-1, ya)); yb = max(0,min(H-1, yb))
        draw_line(draw, (xa,ya), (xb,yb), LINE_COLOR, width=LINE_WIDTH)

    # draw every keypoint (no filtering)
    for i in range(arr.shape[0]):
        x,y,v = arr[i]
        x = float(max(0,min(W-1, x))); y = float(max(0,min(H-1, y)))
        draw_circle(draw, (x,y), KPT_RADIUS, POINT_COLOR)
        if label_mode and label_mode != "none":
            name = KP_NAMES_GT[i] if i < len(KP_NAMES_GT) else f"kp{i}"
            if label_mode == "name":
                txt = name
            elif label_mode == "score":
                txt = f"{v}"
            else:
                txt = f"{name}:{v}"
            draw_label(draw, (x,y), txt)

    if bbox is not None:
        x,y,w,h = bbox
        draw.rectangle([x,y,x+w,y+h], outline=(0,0,255), width=2)

# ======= Main visualize function =======
def visualize_gt_nofilter(gt_json, images_dir, out_dir="gt_nofilter_vis", label="both"):
    os.makedirs(out_dir, exist_ok=True)
    coco = COCO(gt_json)
    img_ids = coco.getImgIds()
    print(f"Found {len(img_ids)} images in GT. Output -> {out_dir}")

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for img_id in img_ids:
        info = coco.loadImgs(img_id)[0]
        file_name = info["file_name"]
        img_path = os.path.join(images_dir, file_name)
        if not os.path.exists(img_path):
            print("Missing:", img_path); continue

        img = Image.open(img_path).convert("RGB")
        W,H = img.size

        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)

        for ann in anns:
            kf = ann.get("keypoints", None)
            if kf is None:
                continue
            try:
                flat = ensure_pixel_coords(kf, W, H, expected_k=K_GT)
            except Exception as e:
                print(f"Skipping ann in image {img_id} due to: {e}")
                continue
            draw_all_gt_on_image(img, flat, label_mode=label, bbox=ann.get("bbox", None))

        out_path = os.path.join(out_dir, f"{img_id}_gt_nofilter.png")
        img.save(out_path)
        print("Saved", out_path)

    print("GT no-filter visualization complete.")

# ======= CLI =======
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out_dir", default="gt_nofilter_vis")
    parser.add_argument("--label", choices=["name","score","both","none"], default="both")
    args = parser.parse_args()

    visualize_gt_nofilter(args.gt, args.images, out_dir=args.out_dir, label=args.label)
