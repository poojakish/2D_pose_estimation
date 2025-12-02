#!/usr/bin/env python3
"""
run_vitpose_batch_with_large.py

Same as your original batch script but updated to support ViTPose "large" and "huge"
checkpoints from Hugging Face (usyd-community collection). Use --model_size large
or --hf_model usyd-community/vitpose-plus-large to load the large model.

Usage examples:
  # single image, use large ViTPose
  python run_vitpose_batch_with_large.py --image /path/to/image.jpg --model_size large

  # batch (left/right folders), explicit HF model id
  python run_vitpose_batch_with_large.py --batch --model_size large
"""
import os
import json
import argparse
import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import AutoProcessor, RTDetrForObjectDetection
import glob
from pathlib import Path

# Try to import ViTPose; required for pose estimation
try:
    from transformers import VitPoseForPoseEstimation
    VITPOSE_AVAILABLE = True
except ImportError:
    VITPOSE_AVAILABLE = False

# Try to import torchvision NMS (optional)
try:
    from torchvision.ops import nms as torchvision_nms
    TORCHVISION_NMS_AVAILABLE = True
except Exception:
    TORCHVISION_NMS_AVAILABLE = False

# --- COCO skeleton (1-based indices as in COCO) -> convert to 0-based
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
    # Draw skeleton
    for kp1_idx, kp2_idx in COCO_SKELETON:
        if kp1_idx >= N or kp2_idx >= N:
            continue
        if scores[kp1_idx] > threshold and scores[kp2_idx] > threshold:
            x1, y1 = keypoints[kp1_idx]
            x2, y2 = keypoints[kp2_idx]
            x1, y1 = int(round(np.clip(x1, 0, img_w - 1))), int(round(np.clip(y1, 0, img_h - 1)))
            x2, y2 = int(round(np.clip(x2, 0, img_w - 1))), int(round(np.clip(y2, 0, img_h - 1)))
            draw.line(((x1, y1), (x2, y2)), fill=(0, 255, 0), width=3)

    # Draw keypoints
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

def process_single_image(image_path, output_dir, models, args):
    """Process a single image and return results"""
    person_processor, person_model, pose_processor, pose_model_instance, device = models
    
    if not os.path.exists(image_path):
        print(f"Warning: Image not found: {image_path}")
        return False

    try:
        # Load image
        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size
        print(f"Processing: {os.path.basename(image_path)} ({img_w}x{img_h})")

        # Detector inference
        inputs = person_processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            det_outputs = person_model(**inputs)

        # post-process detector outputs
        target_sizes = torch.tensor([(img_h, img_w)], device=det_outputs.logits.device)
        det_results = person_processor.post_process_object_detection(det_outputs, target_sizes=target_sizes, threshold=args.det_threshold)
        det_result = det_results[0]

        labels = det_result["labels"].cpu().numpy()
        boxes_xyxy = det_result["boxes"].cpu().numpy()
        scores_all = det_result["scores"].cpu().numpy()

        # Filter person class (COCO person label == 0)
        person_mask = (labels == 0)
        person_boxes_xyxy = boxes_xyxy[person_mask]
        person_scores = scores_all[person_mask]

        # If none found, fallback to whole image
        if len(person_boxes_xyxy) == 0:
            boxes_xywh = np.array([[0, 0, img_w, img_h]], dtype=np.float32)
        else:
            # Keep top-1 person (for single-person datasets)
            best_idx = int(np.argmax(person_scores))
            kept = person_boxes_xyxy[best_idx:best_idx+1]
            boxes_xywh = kept.copy()
            boxes_xywh[:, 2] = boxes_xywh[:, 2] - boxes_xywh[:, 0]
            boxes_xywh[:, 3] = boxes_xywh[:, 3] - boxes_xywh[:, 1]

        boxes_for_processor = [boxes_xywh.tolist()]

        # Pose estimation
        pose_inputs = pose_processor(image, boxes=boxes_for_processor, return_tensors="pt")
        pose_inputs = {k: v.to(device) for k, v in pose_inputs.items()}

        with torch.no_grad():
            # For multi-expert models like ViTPose-Large, we need to provide dataset_index
            if args.model_size in ["large", "huge"]:
                dataset_index_tensor = torch.tensor([args.dataset_index], device=device)
                pose_outputs = pose_model_instance(**pose_inputs, dataset_index=dataset_index_tensor)
            else:
                pose_outputs = pose_model_instance(**pose_inputs)

        pose_results = pose_processor.post_process_pose_estimation(pose_outputs, boxes=boxes_for_processor)
        image_pose_result = pose_results[0]

        # Save JSON
        image_filename = os.path.basename(image_path)
        json_path = save_keypoints_data(image_pose_result, output_dir, image_filename)

        # Draw results
        draw = ImageDraw.Draw(image)
        for i, person in enumerate(image_pose_result):
            kpts = np.asarray(person["keypoints"], dtype=float)
            scores = np.asarray(person["scores"], dtype=float)
            if kpts.max() <= 1.01:
                kpts[:, 0] *= img_w
                kpts[:, 1] *= img_h
            draw_skeleton(draw, kpts, scores, img_w, img_h, threshold=0.3)

        # Save annotated image
        base = os.path.splitext(image_filename)[0]
        out_img_path = os.path.join(output_dir, f"{base}_vitpose_annotated.png")
        image.save(out_img_path)
        
        return True
    
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return False

def process_batch_images(base_data_dir, output_base_dir, models, args):
    """Process all images in left and right folders"""
    
    # Define input folders
    left_folder = os.path.join(base_data_dir, "images", "left")
    right_folder = os.path.join(base_data_dir, "images", "right")
    
    # Define output folders
    left_output = os.path.join(output_base_dir, "left")
    right_output = os.path.join(output_base_dir, "right")
    
    os.makedirs(left_output, exist_ok=True)
    os.makedirs(right_output, exist_ok=True)
    
    # Image extensions to look for
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    
    # Process left folder
    print(f"\n=== Processing LEFT folder: {left_folder} ===")
    left_images = []
    for ext in image_extensions:
        left_images.extend(glob.glob(os.path.join(left_folder, ext)))
        left_images.extend(glob.glob(os.path.join(left_folder, ext.upper())))
    
    left_success = 0
    for img_path in sorted(left_images):
        if process_single_image(img_path, left_output, models, args):
            left_success += 1
    
    print(f"Left folder: {left_success}/{len(left_images)} images processed successfully")
    
    # Process right folder
    print(f"\n=== Processing RIGHT folder: {right_folder} ===")
    right_images = []
    for ext in image_extensions:
        right_images.extend(glob.glob(os.path.join(right_folder, ext)))
        right_images.extend(glob.glob(os.path.join(right_folder, ext.upper())))
    
    right_success = 0
    for img_path in sorted(right_images):
        if process_single_image(img_path, right_output, models, args):
            right_success += 1
    
    print(f"Right folder: {right_success}/{len(right_images)} images processed successfully")
    
    # Create summary
    summary = {
        "processing_date": "2025-11-25",
        "total_images_processed": left_success + right_success,
        "left_folder": {
            "total_images": len(left_images),
            "successful": left_success,
            "failed": len(left_images) - left_success,
            "output_dir": left_output
        },
        "right_folder": {
            "total_images": len(right_images),
            "successful": right_success,
            "failed": len(right_images) - right_success,
            "output_dir": right_output
        }
    }
    
    summary_path = os.path.join(output_base_dir, "vitpose_batch_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n=== BATCH PROCESSING COMPLETE ===")
    print(f"Total images processed: {left_success + right_success}")
    print(f"Summary saved to: {summary_path}")
    print(f"Results saved in: {output_base_dir}")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", "-i", default=None, help="Path to single input image")
    p.add_argument("--batch", "-b", action="store_true", help="Process all images in left/right folders")
    p.add_argument("--data_dir", default="/Users/poojakishore/Downloads/wearmai_assessment/code/2025_11_12 - Assignment Data", help="Base data directory containing images/left and images/right folders")
    p.add_argument("--output_dir", "-o", default="vitpose_large_results_2", help="Output directory")
    p.add_argument("--detector_model", default="PekingU/rtdetr_r50vd_coco_o365", help="RTDETR detector model")
    p.add_argument("--pose_model", default=None, help="Explicit HF ViTPose model id (overrides --model_size)")
    p.add_argument("--model_size", choices=["base", "large", "huge"], default="base", help="ViTPose model size (base/large/huge)")
    p.add_argument("--det_threshold", type=float, default=0.35, help="Detection score threshold")
    p.add_argument("--nms_iou", type=float, default=0.5, help="NMS IoU threshold")
    p.add_argument("--keep_top1", action="store_true", help="Force keep top-1 person box (skip NMS)")
    p.add_argument("--dataset_index", type=int, default=0, help="Dataset index for multi-expert ViTPose models (0-5)")
    return p.parse_args()


def get_vitpose_model_name(model_size):
    """
    Map model_size to a real Hugging Face model id.
    The usyd-community collection provides several ViTPose variants:
      - usyd-community/vitpose-base-simple
      - usyd-community/vitpose-plus-large
      - usyd-community/vitpose-plus-huge
    See: https://huggingface.co/usyd-community (ViTPose collection). :contentReference[oaicite:1]{index=1}
    """
    model_mapping = {
        "base": "usyd-community/vitpose-base-simple",
        "large": "usyd-community/vitpose-plus-large",
        "huge": "usyd-community/vitpose-plus-huge"
    }
    return model_mapping.get(model_size, model_mapping["base"])

def main():
    args = parse_args()
    
    # Validate arguments
    if not args.batch and not args.image:
        # Default to single image if neither specified
        args.image = "/Users/poojakishore/Downloads/wearmai_assessment/code/2025_11_12 - Assignment Data/images/right/dev5_467_r_0001001.jpg"
    
    if args.batch and args.image:
        print("Warning: Both --batch and --image specified. Using batch mode.")
        args.image = None

    device = get_device()
    print("Device:", device)

    # Load models once
    print("Loading models...")
    print("Loading detector:", args.detector_model)
    person_processor = AutoProcessor.from_pretrained(args.detector_model)
    person_model = RTDetrForObjectDetection.from_pretrained(args.detector_model).to(device)

    if not VITPOSE_AVAILABLE:
        raise SystemExit("VitPoseForPoseEstimation not available in transformers. Upgrade transformers to a release that includes ViTPose.")

    # Choose pose model: explicit HF id overrides size choice
    if args.pose_model:
        pose_model_name = args.pose_model
        print(f"Using explicit --pose_model {pose_model_name}")
    else:
        pose_model_name = get_vitpose_model_name(args.model_size)
        print(f"Selected model for size '{args.model_size}': {pose_model_name}")

    # Warn about resource constraints for large/huge
    if args.model_size in ("large", "huge"):
        print("WARNING: 'large' and 'huge' ViTPose models are substantially bigger than 'base'.")
        print("They may require more RAM/VRAM than available on CPU or Mac MPS and may be slow to load.")
        print("If you run out of memory, try: --model_size base OR run on a machine with CUDA/GPU.")

    # Load pose model (this may take longer for large/huge)
    print("Loading pose model:", pose_model_name)
    pose_processor = AutoProcessor.from_pretrained(pose_model_name)
    pose_model_instance = VitPoseForPoseEstimation.from_pretrained(pose_model_name).to(device)

    models = (person_processor, person_model, pose_processor, pose_model_instance, device)

    if args.batch:
        # Batch processing mode
        process_batch_images(args.data_dir, args.output_dir, models, args)
    else:
        # Single image processing mode (same logic as process_single_image but kept inline for clarity)
        if not os.path.exists(args.image):
            raise SystemExit(f"Image not found: {args.image}")

        image = Image.open(args.image).convert("RGB")
        img_w, img_h = image.size
        print(f"Loaded image {args.image} ({img_w}x{img_h})")

        # Detector inference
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

        person_mask = (labels == 0)
        person_boxes_xyxy = boxes_xyxy[person_mask]
        person_scores = scores_all[person_mask]

        if len(person_boxes_xyxy) == 0:
            print("No persons detected -> using full-image fallback")
            boxes_xywh = np.array([[0, 0, img_w, img_h]], dtype=np.float32)
        else:
            best_idx = int(np.argmax(person_scores))
            kept = person_boxes_xyxy[best_idx:best_idx+1]
            print(f"Keeping top-1 box (index {best_idx}, score {float(person_scores[best_idx]):.3f})")
            boxes_xywh = kept.copy()
            boxes_xywh[:, 2] = boxes_xywh[:, 2] - boxes_xywh[:, 0]
            boxes_xywh[:, 3] = boxes_xywh[:, 3] - boxes_xywh[:, 1]

        boxes_for_processor = [boxes_xywh.tolist()]

        pose_inputs = pose_processor(image, boxes=boxes_for_processor, return_tensors="pt")
        pose_inputs = {k: v.to(device) for k, v in pose_inputs.items()}

        with torch.no_grad():
            # For multi-expert models like ViTPose-Large, we need to provide dataset_index
            if args.model_size in ["large", "huge"]:
                dataset_index_tensor = torch.tensor([args.dataset_index], device=device)
                pose_outputs = pose_model_instance(**pose_inputs, dataset_index=dataset_index_tensor)
            else:
                pose_outputs = pose_model_instance(**pose_inputs)

        pose_results = pose_processor.post_process_pose_estimation(pose_outputs, boxes=boxes_for_processor)
        image_pose_result = pose_results[0]

        print(f"Pose model returned {len(image_pose_result)} person(s)")

        # Save JSON
        image_filename = os.path.basename(args.image)
        json_path = save_keypoints_data(image_pose_result, args.output_dir, image_filename)
        print("Saved keypoints JSON to:", json_path)

        # Draw results
        draw = ImageDraw.Draw(image)
        for i, person in enumerate(image_pose_result):
            kpts = np.asarray(person["keypoints"], dtype=float)
            scores = np.asarray(person["scores"], dtype=float)
            if kpts.max() <= 1.01:
                kpts[:, 0] *= img_w
                kpts[:, 1] *= img_h
            print(f"Person {i}: first 5 keypoints (x,y,score):")
            for idx in range(min(5, kpts.shape[0])):
                print(f"  {idx}: ({kpts[idx,0]:.1f}, {kpts[idx,1]:.1f}), s={scores[idx]:.3f}")
            draw_skeleton(draw, kpts, scores, img_w, img_h, threshold=0.3)

        # Save annotated image
        os.makedirs(args.output_dir, exist_ok=True)
        base = os.path.splitext(image_filename)[0]
        out_img_path = os.path.join(args.output_dir, f"{base}_vitpose_annotated.png")
        image.save(out_img_path)
        print("Saved annotated image to:", out_img_path)
        print("Done.")

if __name__ == "__main__":
    main()
