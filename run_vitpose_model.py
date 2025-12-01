# eval_vitpose_coco.py
# pip install torch torchvision transformers pillow opencv-python pycocotools

import os
import json
import torch
from PIL import Image
import numpy as np
from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# ---------- Config (edit paths) ----------
GT_COCO_JSON = "/Users/poojakishore/Downloads/wearmai_assessment/code/Vitpose_model_implementation/ViTPose/data/custom/annotations/annotations_coco_l.json"   # your uploaded GT file
IMAGES_DIR    = '/Users/poojakishore/Downloads/wearmai_assessment/code/2025_11_12 - Assignment Data/images/left'                       # directory with images referenced in GT file
OUT_PRED_JSON = "predictions_coco_pose_left.json"    # output predictions file
DETECTOR_ID   = "PekingU/rtdetr_r50vd_coco_o365"
POSE_MODEL_ID = "usyd-community/vitpose-base-simple"
DET_CONF_THR  = 0.3       # detector confidence threshold
KPT_CONF_THR  = 0.0       # we will include all kpts and let COCO eval handle scores
# ---------------------------------------

# device selection (mac-safe)
if torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print("Device:", device)

# load GT to infer keypoint count and image list
coco_gt = COCO(GT_COCO_JSON)
anns = coco_gt.dataset.get("annotations", [])
if len(anns) == 0:
    raise RuntimeError("Ground-truth file contains no annotations.")
# get keypoint dimension K from first annotation (length/3)
first_kps = anns[0].get("keypoints", [])
K = len(first_kps) // 3
print("Detected GT keypoint count K =", K)

# load models/processors
print("Loading detector:", DETECTOR_ID)
det_processor = AutoProcessor.from_pretrained(DETECTOR_ID)
det_model = RTDetrForObjectDetection.from_pretrained(DETECTOR_ID).to(device)

print("Loading pose model:", POSE_MODEL_ID)
pose_processor = AutoProcessor.from_pretrained(POSE_MODEL_ID)
pose_model = VitPoseForPoseEstimation.from_pretrained(POSE_MODEL_ID).to(device)

# helper: convert boxes from xyxy -> xywh (pixel coords)
def xyxy_to_xywh(box):
    x1,y1,x2,y2 = box
    return [float(x1), float(y1), float(x2-x1), float(y2-y1)]

# iterate images in GT and run inference
predictions = []  # list of COCO-style predictions
img_ids = coco_gt.getImgIds()
print(f"Running inference for {len(img_ids)} images...")

for img_id in img_ids:
    img_info = coco_gt.loadImgs(img_id)[0]
    file_name = img_info["file_name"]
    img_path = os.path.join(IMAGES_DIR, file_name)
    if not os.path.exists(img_path):
        print(f"WARNING: image file not found: {img_path} — skipping")
        continue

    image = Image.open(img_path).convert("RGB")
    W, H = image.size

    # 1) detector
    det_inputs = det_processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        det_outputs = det_model(**det_inputs)
    det_results = det_processor.post_process_object_detection(
        det_outputs,
        target_sizes=torch.tensor([(H, W)], device=device),
        threshold=DET_CONF_THR
    )
    boxes_xyxy = []
    scores = []
    labels = []
    if len(det_results) > 0:
        r = det_results[0]
        boxes = r.get("boxes", None)
        labs = r.get("labels", None)
        scs = r.get("scores", None)
        if boxes is not None:
            boxes = boxes.cpu().numpy()
            labs = labs.cpu().numpy() if labs is not None else np.zeros(len(boxes), dtype=int)
            scs = scs.cpu().numpy() if scs is not None else np.ones(len(boxes), dtype=float)
            # filter person class == 0 (COCO)
            mask = (labs == 0)
            if mask.sum() == 0:
                # fallback: use all boxes > threshold
                mask = np.ones(len(boxes), dtype=bool)
            sel_idx = np.where(mask)[0]
            for i in sel_idx:
                boxes_xyxy.append(boxes[i].tolist())
                scores.append(float(scs[i]))
                labels.append(int(labs[i]))

    if len(boxes_xyxy) == 0:
        # no detected person in image
        continue

    # convert to xywh
    boxes_xywh = [xyxy_to_xywh(b) for b in boxes_xyxy]

    # 2) pose model (processor expects list-of-lists for boxes per image)
    pose_inputs = pose_processor(images=image, boxes=[boxes_xywh], return_tensors="pt").to(device)
    with torch.no_grad():
        pose_outputs = pose_model(**pose_inputs)

    # post-process (processor helper)
    if hasattr(pose_processor, "post_process_pose_estimation"):
        pose_results = pose_processor.post_process_pose_estimation(pose_outputs, boxes=[boxes_xywh], threshold=KPT_CONF_THR)
    else:
        raise RuntimeError("pose_processor.post_process_pose_estimation not available for this model/transformers version.")

    # pose_results[0] is a list per person of dicts {"keypoints":(K,2),"scores":(K,)}
    persons = pose_results[0]

    # For COCO keypoint eval we must produce flattened [x1,y1,score1,...,xK,yK,scoreK] and an overall 'score' for the person
    for i, person in enumerate(persons):
        kpts = np.array(person["keypoints"])  # (K_model,2)
        kpt_scores = np.array(person.get("scores", np.ones(kpts.shape[0])))

        # If model K != GT K, pad or trim. WARNING: this assumes same ordering or that padding/trimming is acceptable.
        k_model = kpts.shape[0]
        if k_model < K:
            # pad with zeros (x,y,score) for missing keypoints
            pad = np.zeros((K - k_model, 2), dtype=float)
            kpts = np.vstack([kpts, pad])
            kpt_scores = np.concatenate([kpt_scores, np.zeros(K - k_model)])
        elif k_model > K:
            # trim extra keypoints
            kpts = kpts[:K]
            kpt_scores = kpt_scores[:K]

        # flatten to COCO format
        kpt_flat = []
        for (x,y),s in zip(kpts.tolist(), kpt_scores.tolist()):
            # ensure numeric floats (COCO expects numbers)
            kpt_flat.extend([float(x), float(y), float(s)])
        # overall person score - use mean of keypoint scores or detection score if available
        person_score = float(np.mean(kpt_scores)) if np.any(kpt_scores) else float(scores[i] if i < len(scores) else 0.0)

        pred = {
            "image_id": int(img_id),
            "category_id": 1,
            "keypoints": kpt_flat,
            "score": person_score
        }
        predictions.append(pred)

    # optionally print progress
    if len(predictions) % 100 == 0:
        print(f"Accumulated predictions: {len(predictions)}")

# save predictions
print(f"Saving {len(predictions)} predictions to {OUT_PRED_JSON}")
with open(OUT_PRED_JSON, "w") as f:
    json.dump(predictions, f)

# --------- Run COCO keypoints evaluation ---------
# print("Loading predictions into COCO API...")
# coco_dt = coco_gt.loadRes(OUT_PRED_JSON)
# coco_eval = COCOeval(coco_gt, coco_dt, iouType='keypoints')
# coco_eval.evaluate()
# coco_eval.accumulate()
# coco_eval.summarize()  # prints AP/AR metrics

print("Done.")
