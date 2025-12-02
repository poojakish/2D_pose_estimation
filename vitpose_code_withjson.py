#!/usr/bin/env python3
"""
run_vitpose_final_with_overlay.py

Saves per-image:
 - overlay/annotated image: <base>_overlay.png   (also preserves <base>_vitpose_annotated.png)
 - per-image vitpose JSON: <base>_vitpose_data.json
 - per-image detector JSON: <base>_cocodet.json
 - per-image full prediction JSON: <base>_full_prediction.json

Saves aggregated:
 - final predictions JSON: --out_final_json (defaults to predictions_final.json)
 - COCO-style keypoint predictions: --out_pred_json (unchanged)
"""
import os
import json
import argparse
import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import AutoProcessor, RTDetrForObjectDetection
import glob

# Try to import ViTPose; required for pose estimation
try:
    from transformers import VitPoseForPoseEstimation
    VITPOSE_AVAILABLE = True
except ImportError:
    VITPOSE_AVAILABLE = False

# COCO skeleton (1-based -> 0-based)
COCO_SKELETON_1BASED = [
    [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
    [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],
    [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],
    [2, 4], [3, 5], [4, 6], [5, 7]
]
COCO_SKELETON = [(a - 1, b - 1) for a, b in COCO_SKELETON_1BASED]

COCO_KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def draw_skeleton(draw, keypoints, scores, img_w, img_h, threshold=0.3):
    N = len(keypoints)
    for kp1_idx, kp2_idx in COCO_SKELETON:
        if kp1_idx >= N or kp2_idx >= N:
            continue
        if scores[kp1_idx] > threshold and scores[kp2_idx] > threshold:
            x1, y1 = keypoints[kp1_idx]
            x2, y2 = keypoints[kp2_idx]
            x1, y1 = int(round(np.clip(x1, 0, img_w - 1))), int(round(np.clip(y1, 0, img_h - 1)))
            x2, y2 = int(round(np.clip(x2, 0, img_w - 1))), int(round(np.clip(y2, 0, img_h - 1)))
            draw.line(((x1, y1), (x2, y2)), fill=(0, 255, 0), width=3)

    for i, ((x, y), score) in enumerate(zip(keypoints, scores)):
        if score <= threshold:
            continue
        x_i = int(round(np.clip(x, 0, img_w - 1)))
        y_i = int(round(np.clip(y, 0, img_h - 1)))
        r = 4
        if i < 5:
            color = (255, 255, 0)
        elif i < 11:
            color = (255, 0, 255)
        else:
            color = (0, 255, 255)
        draw.ellipse((x_i - r, y_i - r, x_i + r, y_i + r), fill=color, outline=(255, 255, 255))

def save_keypoints_data(pose_results, output_dir, image_filename):
    os.makedirs(output_dir, exist_ok=True)
    persons = []
    for i, p in enumerate(pose_results):
        kpts = np.asarray(p["keypoints"]).tolist()
        scores = np.asarray(p["scores"]).tolist()
        persons.append({
            "person_id": i,
            "keypoints": kpts,
            "scores": scores,
            "keypoint_names": COCO_KEYPOINT_NAMES
        })
    base = os.path.splitext(image_filename)[0]
    json_path = os.path.join(output_dir, f"{base}_vitpose_data.json")
    with open(json_path, "w") as f:
        json.dump({"image_file": image_filename, "num_persons": len(persons), "persons": persons}, f, indent=2)
    return json_path

def save_cocostyle_detections(det_result, output_dir, image_filename, image_size=None):
    os.makedirs(output_dir, exist_ok=True)
    base = os.path.splitext(image_filename)[0]
    out_path = os.path.join(output_dir, f"{base}_cocodet.json")

    boxes = det_result.get("boxes")
    scores = det_result.get("scores")
    labels = det_result.get("labels")

    if isinstance(boxes, torch.Tensor):
        boxes_np = boxes.cpu().numpy()
    else:
        boxes_np = np.asarray(boxes)

    if isinstance(scores, torch.Tensor):
        scores_np = scores.cpu().numpy()
    else:
        scores_np = np.asarray(scores)

    if isinstance(labels, torch.Tensor):
        labels_np = labels.cpu().numpy()
    else:
        labels_np = np.asarray(labels)

    preds = []
    for i in range(len(scores_np)):
        x1, y1, x2, y2 = boxes_np[i].tolist()
        w = x2 - x1
        h = y2 - y1
        preds.append({
            "bbox": [float(x1), float(y1), float(w), float(h)],
            "score": float(scores_np[i]),
            "category_id": int(labels_np[i])
        })

    top = {"image_file": image_filename}
    if image_size is not None:
        top["image_size"] = {"width": int(image_size[0]), "height": int(image_size[1])}
    top["predictions"] = preds

    with open(out_path, "w") as f:
        json.dump(top, f, indent=2)

    return out_path

def flatten_keypoints_for_coco(kpts_xy, kpt_scores, K_target):
    kpts = np.array(kpts_xy)
    scores = np.array(kpt_scores)
    k_model = kpts.shape[0]
    if k_model < K_target:
        pad_n = K_target - k_model
        kpts = np.vstack([kpts, np.zeros((pad_n, 2), dtype=float)])
        scores = np.concatenate([scores, np.zeros(pad_n, dtype=float)])
    elif k_model > K_target:
        kpts = kpts[:K_target]
        scores = scores[:K_target]

    flat = []
    for (x, y), s in zip(kpts.tolist(), scores.tolist()):
        flat.extend([float(x), float(y), float(s)])
    return flat

def process_single_image(image_path, output_dir, models, args, image_id=None, K_target=None, return_all_persons=False):
    """
    Returns: success(bool), coco_preds(list), final_entry(dict)
    final_entry is what will go into the aggregated final JSON (one entry per image).
    """
    person_processor, person_model, pose_processor, pose_model_instance, device = models

    if not os.path.exists(image_path):
        print(f"Warning: Image not found: {image_path}")
        return False, [], None

    try:
        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size
        image_filename = os.path.basename(image_path)
        print(f"Processing: {image_filename} ({img_w}x{img_h})")

        # Detector
        inputs = person_processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            det_outputs = person_model(**inputs)

        target_sizes = torch.tensor([(img_h, img_w)], device=det_outputs.logits.device)
        det_results = person_processor.post_process_object_detection(det_outputs, target_sizes=target_sizes, threshold=args.det_threshold)
        det_result = det_results[0]

        labels = det_result["labels"].cpu().numpy()
        boxes_xyxy = det_result["boxes"].cpu().numpy()
        scores_all = det_result["scores"].cpu().numpy()

        # Save per-image detector JSON
        cocodet_path = save_cocostyle_detections(det_result, output_dir, image_filename, image_size=(img_w, img_h))
        print("Saved COCO-style detections to:", cocodet_path)

        # Filter person class (COCO person label == 0)
        person_mask = (labels == 0)
        person_boxes_xyxy = boxes_xyxy[person_mask]
        person_scores = scores_all[person_mask]

        if len(person_boxes_xyxy) == 0:
            # fallback whole image
            boxes_xywh = np.array([[0, 0, img_w, img_h]], dtype=np.float32)
            det_scores_for_pose = [1.0]
        else:
            if return_all_persons:
                boxes_xywh = person_boxes_xyxy.copy()
                boxes_xywh[:, 2] = boxes_xywh[:, 2] - boxes_xywh[:, 0]
                boxes_xywh[:, 3] = boxes_xywh[:, 3] - boxes_xywh[:, 1]
                det_scores_for_pose = list(person_scores.astype(float))
            else:
                best_idx = int(np.argmax(person_scores))
                kept = person_boxes_xyxy[best_idx:best_idx+1]
                boxes_xywh = kept.copy()
                boxes_xywh[:, 2] = boxes_xywh[:, 2] - boxes_xywh[:, 0]
                boxes_xywh[:, 3] = boxes_xywh[:, 3] - boxes_xywh[:, 1]
                det_scores_for_pose = [float(person_scores[best_idx])]

        # Prepare for pose: list-of-lists per image (we have single image => [boxes_xywh])
        boxes_for_processor = [boxes_xywh.tolist()]

        pose_inputs = pose_processor(image, boxes=boxes_for_processor, return_tensors="pt")
        pose_inputs = {k: v.to(device) for k, v in pose_inputs.items()}

        with torch.no_grad():
            if args.model_size in ["large", "huge"]:
                dataset_index_tensor = torch.tensor([args.dataset_index], device=device)
                pose_outputs = pose_model_instance(**pose_inputs, dataset_index=dataset_index_tensor)
            else:
                pose_outputs = pose_model_instance(**pose_inputs)

        pose_results = pose_processor.post_process_pose_estimation(pose_outputs, boxes=boxes_for_processor)
        persons = pose_results[0]  # list of dicts {"keypoints":(K,2), "scores":(K,)}

        # Save per-image vitpose JSON
        json_path = save_keypoints_data(persons, output_dir, image_filename)
        print("Saved keypoints JSON to:", json_path)

        # Draw annotated image (overlay)
        draw = ImageDraw.Draw(image)
        for person in persons:
            kpts = np.asarray(person["keypoints"], dtype=float)
            scores = np.asarray(person["scores"], dtype=float)
            if kpts.max() <= 1.01:
                kpts[:, 0] *= img_w
                kpts[:, 1] *= img_h
            draw_skeleton(draw, kpts, scores, img_w, img_h, threshold=0.3)

        base = os.path.splitext(image_filename)[0]
        annotated_path = os.path.join(output_dir, f"{base}_vitpose_annotated.png")
        overlay_path = os.path.join(output_dir, f"{base}_overlay.png")
        # Save both filenames (annotated preserved for compat; overlay is final requested filename)
        image.save(annotated_path)
        image.save(overlay_path)
        print("Saved annotated image to:", annotated_path)
        print("Saved overlay image to:", overlay_path)

        # Build COCO-style keypoint predictions
        coco_preds = []
        # determine K_target (if not given) from model output (if any persons) else default 17
        if K_target is None:
            if len(persons) > 0:
                K_used = int(np.array(persons[0]["keypoints"]).shape[0])
            else:
                K_used = 17
        else:
            K_used = int(K_target)

        # For each detected person in persons, create prediction entry
        for i, person in enumerate(persons):
            kpts = np.array(person["keypoints"])
            kpt_scores = np.array(person.get("scores", np.ones(kpts.shape[0])))
            kpt_flat = flatten_keypoints_for_coco(kpts, kpt_scores, K_used)
            # person score: mean of keypoint scores (if exist) else det score
            person_score = float(np.mean(kpt_scores)) if kpt_scores.size > 0 else (det_scores_for_pose[i] if i < len(det_scores_for_pose) else 0.0)
            pred = {
                "image_id": int(image_id) if image_id is not None else None,
                "category_id": 1,
                "keypoints": kpt_flat,
                "score": person_score
            }
            coco_preds.append(pred)

        # Build final entry for aggregated JSON
        # Detector entries
        boxes_np = det_result["boxes"].cpu().numpy().tolist() if isinstance(det_result["boxes"], torch.Tensor) else np.asarray(det_result["boxes"]).tolist()
        scores_np = det_result["scores"].cpu().numpy().tolist() if isinstance(det_result["scores"], torch.Tensor) else np.asarray(det_result["scores"]).tolist()
        labels_np = det_result["labels"].cpu().numpy().tolist() if isinstance(det_result["labels"], torch.Tensor) else np.asarray(det_result["labels"]).tolist()

        det_entries = []
        for b, s, l in zip(boxes_np, scores_np, labels_np):
            det_entries.append({
                "bbox_xyxy": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                "bbox_xywh": [float(b[0]), float(b[1]), float(b[2]-b[0]), float(b[3]-b[1])],
                "score": float(s),
                "label": int(l)
            })

        pose_entries = []
        for i, person in enumerate(persons):
            kpts = np.array(person["keypoints"], dtype=float)
            scores = np.array(person.get("scores", np.ones(kpts.shape[0])), dtype=float)
            # convert normalized -> pixel coords if needed
            if kpts.max() <= 1.01:
                kpts_pixels = kpts.copy()
                kpts_pixels[:,0] *= img_w
                kpts_pixels[:,1] *= img_h
                kpts_list = kpts_pixels.tolist()
            else:
                kpts_list = kpts.tolist()
            pose_entries.append({
                "person_id": i,
                "keypoints_xy": [[float(x), float(y)] for x,y in kpts_list],
                "keypoint_scores": [float(s) for s in scores.tolist()]
            })

        final_entry = {
            "image_id": int(image_id) if image_id is not None else None,
            "image_file": image_filename,
            "image_size": {"width": int(img_w), "height": int(img_h)},
            "overlay_path": os.path.basename(overlay_path),  # relative filename
            "detections": det_entries,
            "poses": pose_entries
        }

        # Save per-image full prediction JSON (optional, kept)
        fullpred_path = os.path.join(output_dir, f"{base}_full_prediction.json")
        with open(fullpred_path, "w") as f:
            json.dump(final_entry, f, indent=2)
        print("Saved per-image final JSON to:", fullpred_path)

        return True, coco_preds, final_entry

    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return False, [], None

def process_single_folder_images(images_folder, output_dir, models, args, start_image_id=1, K_target=None, return_all_persons=False):
    os.makedirs(output_dir, exist_ok=True)
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    imgs = []
    for ext in image_extensions:
        imgs.extend(glob.glob(os.path.join(images_folder, ext)))
        imgs.extend(glob.glob(os.path.join(images_folder, ext.upper())))
    imgs = sorted(imgs)

    all_coco_predictions = []
    all_final_entries = []
    next_image_id = start_image_id
    success_count = 0

    print(f"\n=== Processing FOLDER: {images_folder} ===")
    print(f"Found {len(imgs)} images")

    for img_path in imgs:
        image_id = next_image_id
        ok, coco_preds, final_entry = process_single_image(img_path, output_dir, models, args, image_id=image_id, K_target=K_target, return_all_persons=return_all_persons)
        if ok:
            success_count += 1
            all_coco_predictions.extend(coco_preds)
            if final_entry is not None:
                all_final_entries.append(final_entry)
            next_image_id += 1

    summary = {
        "processing_date": "2025-11-25",
        "total_images_found": len(imgs),
        "successful": success_count,
        "failed": len(imgs) - success_count,
        "images_folder": images_folder,
        "output_dir": output_dir
    }
    summary_path = os.path.join(output_dir, "vitpose_batch_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_path}")

    return all_coco_predictions, all_final_entries

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", "-i", default=None, help="Path to single input image")
    p.add_argument("--batch", "-b", action="store_true", help="Process all images in a folder")
    p.add_argument("--images_folder", "-f", default=None, help="Folder containing images to process (batch mode). If not provided, --data_dir will be used.")
    p.add_argument("--data_dir", default=".", help="Fallback base data directory (used if --images_folder is not provided)")
    p.add_argument("--output_dir", "-o", default="vitpose_results", help="Output directory")
    p.add_argument("--detector_model", default="PekingU/rtdetr_r50vd_coco_o365", help="RTDETR detector model")
    p.add_argument("--pose_model", default=None, help="Explicit HF ViTPose model id (overrides --model_size)")
    p.add_argument("--model_size", choices=["base", "large", "huge"], default="large", help="ViTPose model size (base/large/huge)")
    p.add_argument("--det_threshold", type=float, default=0.35, help="Detection score threshold")
    p.add_argument("--dataset_index", type=int, default=0, help="Dataset index for multi-expert ViTPose models (0-5)")
    p.add_argument("--out_pred_json", default="predictions_coco_pose.json", help="Aggregated COCO-style predictions JSON filename (saved in output_dir)")
    p.add_argument("--out_final_json", default="predictions_final.json", help="Aggregated final predictions JSON filename (saved in output_dir)")
    p.add_argument("--start_image_id", type=int, default=1, help="Starting image_id for aggregated predictions when no GT mapping is provided")
    p.add_argument("--all_persons", action="store_true", help="Run pose on all detected person boxes (otherwise keep top-1).")
    return p.parse_args()

def get_vitpose_model_name(model_size):
    model_mapping = {
        "base": "usyd-community/vitpose-base-simple",
        "large": "usyd-community/vitpose-plus-large",
        "huge": "usyd-community/vitpose-plus-huge"
    }
    return model_mapping.get(model_size, model_mapping["base"])

def main():
    args = parse_args()

    if not args.batch and not args.image:
        print("No --image or --batch provided. Exiting.")
        return

    if args.batch and args.image:
        print("Warning: Both --batch and --image specified. Using batch mode.")
        args.image = None

    device = get_device()
    print("Device:", device)

    print("Loading detector:", args.detector_model)
    person_processor = AutoProcessor.from_pretrained(args.detector_model)
    person_model = RTDetrForObjectDetection.from_pretrained(args.detector_model).to(device)

    if not VITPOSE_AVAILABLE:
        raise SystemExit("VitPoseForPoseEstimation not available in transformers. Upgrade transformers to a release that includes ViTPose.")

    if args.pose_model:
        pose_model_name = args.pose_model
        print(f"Using explicit --pose_model {pose_model_name}")
    else:
        pose_model_name = get_vitpose_model_name(args.model_size)
        print(f"Selected model for size '{args.model_size}': {pose_model_name}")

    print("Loading pose model:", pose_model_name)
    pose_processor = AutoProcessor.from_pretrained(pose_model_name)
    pose_model_instance = VitPoseForPoseEstimation.from_pretrained(pose_model_name).to(device)

    models = (person_processor, person_model, pose_processor, pose_model_instance, device)

    os.makedirs(args.output_dir, exist_ok=True)

    if args.batch:
        if args.images_folder:
            images_folder = args.images_folder
        else:
            images_folder = os.path.join(args.data_dir, "images")
        if not os.path.isdir(images_folder):
            raise SystemExit(f"Images folder not found: {images_folder}")

        coco_preds, final_entries = process_single_folder_images(images_folder, args.output_dir, models, args, start_image_id=args.start_image_id, K_target=None, return_all_persons=args.all_persons)

        out_pred_path = os.path.join(args.output_dir, args.out_pred_json)
        with open(out_pred_path, "w") as f:
            json.dump(coco_preds, f)
        print("Saved COCO-style predictions JSON:", out_pred_path)

        out_final_path = os.path.join(args.output_dir, args.out_final_json)
        with open(out_final_path, "w") as f:
            json.dump(final_entries, f, indent=2)
        print("Saved final aggregated predictions JSON:", out_final_path)

    else:
        if not os.path.exists(args.image):
            raise SystemExit(f"Image not found: {args.image}")
        success, coco_preds, final_entry = process_single_image(args.image, args.output_dir, models, args, image_id=args.start_image_id, K_target=None, return_all_persons=args.all_persons)
        if success:
            out_pred_path = os.path.join(args.output_dir, args.out_pred_json)
            with open(out_pred_path, "w") as f:
                json.dump(coco_preds, f)
            print("Saved COCO-style predictions JSON:", out_pred_path)

            out_final_path = os.path.join(args.output_dir, args.out_final_json)
            with open(out_final_path, "w") as f:
                json.dump([final_entry] if final_entry is not None else [], f, indent=2)
            print("Saved final aggregated predictions JSON:", out_final_path)
        else:
            print("Processing failed; no predictions saved.")

    print("Done.")

if __name__ == "__main__":
    main()
