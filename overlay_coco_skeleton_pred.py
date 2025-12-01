# overlay_coco_skeleton_by_order.py
"""
Overlay COCO-style pose skeletons on images, mapping predictions to images by file order
when explicit file_name/image mapping isn't available.

Usage:
  python overlay_coco_skeleton_by_order.py predictions_coco_pose.json --images ./images --out ./overlaid
  python overlay_coco_skeleton_by_order.py predictions_coco_pose.json --images ./images --coco-images-json coco_annotations.json
"""

import json
import os
import argparse
from PIL import Image, ImageDraw, ImageFont
import numpy as np

# COCO keypoint names and skeleton (0-based indices)
COCO_KP_NAMES = [
    "nose","left_eye","right_eye","left_ear","right_ear",
    "left_shoulder","right_shoulder","left_elbow","right_elbow",
    "left_wrist","right_wrist","left_hip","right_hip",
    "left_knee","right_knee","left_ankle","right_ankle"
]

COCO_SKELETON = [
    (15,13), (13,11), (16,14), (14,12),
    (11,12), (5,11), (6,12), (5,6),
    (5,7), (7,9), (6,8), (8,10),
    (1,2), (0,1), (0,2), (1,3), (2,4), (3,5), (4,6)
]

def valid_kp(x, y, v, img_w, img_h, v_thr=0.3, margin=1):
    if v is None:
        return False
    if v < v_thr:
        return False
    if not np.isfinite(x) or not np.isfinite(y):
        return False
    if abs(x) < 1e-3 and abs(y) < 1e-3:
        return False
    if x < -margin or x > img_w + margin or y < -margin or y > img_h + margin:
        return False
    return True

def build_coco_images_map(coco_json_path):
    """Build map image_id -> file_name from a COCO-style json that contains "images" list."""
    with open(coco_json_path, "r") as f:
        j = json.load(f)
    images = j.get("images", [])
    m = {}
    for img in images:
        img_id = img.get("id")
        fn = img.get("file_name")
        if img_id is not None and fn:
            m[int(img_id)] = fn
    return m

def list_sorted_image_files(images_folder, exts=(".jpg", ".jpeg", ".png")):
    """Return lexicographically sorted list of image file paths in folder."""
    files = [f for f in os.listdir(images_folder) if os.path.splitext(f)[1].lower() in exts]
    files_sorted = sorted(files)
    return [os.path.join(images_folder, f) for f in files_sorted]

def find_image_file_for_det(det, images_folder, sorted_files, coco_images_map=None, det_index=None):
    """
    Resolve image file path for a prediction det:
     - prefer det['file_name'] if present
     - else use coco_images_map[image_id] if provided
     - else use sorted_files[det_index] (mapping by ordering)
     - returns None if nothing found
    """
    # 1) explicit file_name inside detection
    fn = det.get("file_name")
    if fn and images_folder is not None:
        fp = os.path.join(images_folder, fn)
        if os.path.exists(fp):
            return fp
    # 2) mapping from coco images json via image_id
    img_id = det.get("image_id")
    if coco_images_map and img_id is not None:
        mapped = coco_images_map.get(int(img_id))
        if mapped:
            fp = os.path.join(images_folder, mapped)
            if os.path.exists(fp):
                return fp
    # 3) try common extensions with image_id as basename
    if images_folder is not None and img_id is not None:
        for ext in (".jpg", ".jpeg", ".png"):
            fp = os.path.join(images_folder, f"{img_id}{ext}")
            if os.path.exists(fp):
                return fp
    # 4) fall back to mapping by sort order using det_index
    if sorted_files and det_index is not None and det_index < len(sorted_files):
        return sorted_files[det_index]
    return None

def draw_overlay_on_image(pil_img, keypoints, score=None,
                          kp_thr=0.3, line_width=4,
                          joint_radius=4, overlay_alpha=160):
    """Draw skeleton on a semi-transparent overlay and composite onto pil_img (RGB)."""
    if pil_img.mode != "RGBA":
        base = pil_img.convert("RGBA")
    else:
        base = pil_img.copy()

    img_w, img_h = base.size
    overlay = Image.new("RGBA", base.size, (0,0,0,0))
    draw = ImageDraw.Draw(overlay)

    # unpack kps
    kps = []
    for i in range(0, len(keypoints), 3):
        x = float(keypoints[i])
        y = float(keypoints[i+1])
        v = float(keypoints[i+2])
        kps.append((x,y,v))

    limb_color = (8, 214, 167, overlay_alpha)   # RGBA
    joint_fill = (255, 220, 0, overlay_alpha)
    joint_outline = (0,0,0, overlay_alpha)

    # draw limbs
    for a,b in COCO_SKELETON:
        xa, ya, va = kps[a]
        xb, yb, vb = kps[b]
        if valid_kp(xa,ya,va,img_w,img_h,v_thr=kp_thr) and valid_kp(xb,yb,vb,img_w,img_h,v_thr=kp_thr):
            draw.line((xa,ya, xb,yb), width=line_width, fill=limb_color)

    # draw joints
    for (x,y,v) in kps:
        if valid_kp(x,y,v,img_w,img_h,v_thr=kp_thr):
            r = joint_radius
            draw.ellipse((x-r, y-r, x+r, y+r), fill=joint_fill, outline=joint_outline)

    # score label
    if score is not None:
        try:
            fnt = ImageFont.load_default()
        except Exception:
            fnt = None
        txt = f"{score:.3f}"
        text_pos = (6, 6)
        draw.rectangle((text_pos[0]-2, text_pos[1]-2, text_pos[0]+58, text_pos[1]+12), fill=(0,0,0,overlay_alpha//2))
        draw.text(text_pos, txt, fill=(255,255,255,255), font=fnt)

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    return composed

def visualize_predictions_overlay_by_order(pred_json_path, images_folder, out_folder="out_overlaid",
                                           coco_images_json=None, kp_thr=0.3):
    """
    images_folder is REQUIRED for overlaying.
    If coco_images_json is provided, mapping image_id->file_name will be used when available.
    Otherwise predictions are assigned to images by lexicographic order of filenames.
    """
    if images_folder is None:
        raise ValueError("images_folder is required for overlaying on images.")

    os.makedirs(out_folder, exist_ok=True)

    # load predictions
    with open(pred_json_path, "r") as f:
        preds = json.load(f)

    # build coco map if available
    coco_map = None
    if coco_images_json is not None:
        coco_map = build_coco_images_map(coco_images_json)

    # collect sorted image files
    sorted_files = list_sorted_image_files(images_folder)
    if len(sorted_files) == 0:
        raise ValueError(f"No images found in images folder: {images_folder}")

    # warn if counts mismatch but continue
    if len(preds) != len(sorted_files):
        print(f"[warn] prediction count ({len(preds)}) != image file count ({len(sorted_files)}). "
              "Mapping will use available resources: prefer file_name/image_id mapping, otherwise by index order.")

    saved = []
    for i, det in enumerate(preds):
        kps = det.get("keypoints")
        if not kps:
            print(f"[warn] prediction {i} has no keypoints -> skipping")
            continue
        score = det.get("score", None)
        img_fp = find_image_file_for_det(det, images_folder, sorted_files, coco_images_map=coco_map, det_index=i)
        if img_fp is None:
            print(f"[warn] image for detection {i} not found -> skipping")
            continue

        pil_img = Image.open(img_fp).convert("RGB")
        out_img = draw_overlay_on_image(pil_img, kps, score=score, kp_thr=kp_thr)
        image_basename = os.path.splitext(os.path.basename(img_fp))[0]
        out_path = os.path.join(out_folder, f"{image_basename}_overlaid_pred{i}.jpg")
        out_img.save(out_path, quality=95)
        saved.append(out_path)
        print("saved", out_path)

    print(f"done. saved {len(saved)} images to {out_folder}")
    return saved

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pred_json", help="COCO-style predictions JSON (list of detections)")
    parser.add_argument("--images", required=True, help="folder containing original images (required for overlay)")
    parser.add_argument("--out", default="out_overlaid", help="output folder to write overlaid images")
    parser.add_argument("--kp_thr", type=float, default=0.3, help="keypoint confidence threshold")
    parser.add_argument("--coco-images-json", default=None, help="optional COCO annotations JSON mapping image_id -> file_name")
    args = parser.parse_args()

    visualize_predictions_overlay_by_order(args.pred_json, images_folder=args.images, out_folder=args.out,
                                           coco_images_json=args.coco_images_json, kp_thr=args.kp_thr)
