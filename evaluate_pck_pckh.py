import json
import numpy as np
import argparse
from collections import defaultdict
from pycocotools.coco import COCO

# The 31 keypoints in your dataset
KP_NAMES = [
 "ankle_l","ankle_r","asis_l","asis_r","calf_mid_l","calf_mid_r","elbow_l","elbow_r",
 "foot_l","foot_r","hip_l","hip_r","knee_l","knee_lat_l","knee_lat_r","knee_med_l","knee_med_r",
 "knee_r","l1t12","mal_lat_l","mal_lat_r","mal_med_l","mal_med_r","pelvis",
 "shoulder_l","shoulder_r","t1c7","thigh_mid_l","thigh_mid_r","wrist_l","wrist_r"
]

K = len(KP_NAMES)

def compute_distance(p1, p2):
    return np.linalg.norm(p1 - p2)

def get_head_length(gt_kp):
    """
    Approximate head length using shoulder_l ↔ shoulder_r.
    """
    idx_l = KP_NAMES.index("shoulder_l")
    idx_r = KP_NAMES.index("shoulder_r")
    p1 = gt_kp[idx_l,:2]
    p2 = gt_kp[idx_r,:2]

    if p1.sum()==0 or p2.sum()==0:
        return 60.0  # fallback
    return compute_distance(p1, p2)

def get_torso_length(gt_kp):
    """
    Torso length: hip_l ↔ shoulder_l
    """
    idx_s = KP_NAMES.index("shoulder_l")
    idx_h = KP_NAMES.index("hip_l")
    p1 = gt_kp[idx_s,:2]
    p2 = gt_kp[idx_h,:2]

    if p1.sum()==0 or p2.sum()==0:
        return 100.0
    return compute_distance(p1, p2)

def evaluate_pck(gt_file, pred_file, alpha_list=[0.2,0.5]):
    coco = COCO(gt_file)
    preds = json.load(open(pred_file))

    # Index predictions by image_id
    pred_by_img = defaultdict(list)
    for p in preds:
        pred_by_img[p["image_id"]].append(p)

    # metrics containers
    results = {alpha: np.zeros(K) for alpha in alpha_list}
    counts  = np.zeros(K)

    results_pckh = np.zeros(K)
    counts_pckh  = np.zeros(K)

    for ann in coco.dataset['annotations']:
        img_id = ann['image_id']
        gt_kp = np.array(ann['keypoints']).reshape(K,3)

        if img_id not in pred_by_img:
            continue

        pred = pred_by_img[img_id][0]  # assume one person per image (your dataset)
        pred_kp = np.array(pred['keypoints']).reshape(K,3)

        # Increase denominators
        counts += (gt_kp[:,2] > 0)
        counts_pckh += (gt_kp[:,2] > 0)

        # Normalizers
        bbox = ann['bbox']
        bbox_size = max(bbox[2], bbox[3])
        torso_len = get_torso_length(gt_kp)
        head_len  = get_head_length(gt_kp)

        for j in range(K):
            if gt_kp[j,2] == 0:
                continue

            gt_point  = gt_kp[j,:2]
            pr_point  = pred_kp[j,:2]
            dist      = compute_distance(gt_point, pr_point)

            # torso-normalised PCK
            for alpha in alpha_list:
                if dist / torso_len < alpha:
                    results[alpha][j] += 1

            # PCKh
            if dist / head_len < 0.5:
                results_pckh[j] += 1

    # Final metrics
    pck = {alpha: results[alpha] / counts for alpha in alpha_list}
    pckh = results_pckh / counts_pckh

    return pck, pckh

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True)
    parser.add_argument("--pred", required=True)
    args = parser.parse_args()

    pck, pckh = evaluate_pck(args.gt, args.pred)

    print("\n======== PCK RESULTS ========")
    for alpha,val in pck.items():
        print(f"\nPCK@{alpha}:")
        for j in range(K):
            print(f"  {KP_NAMES[j]:15s}: {val[j]:.3f}")
        print(f"Overall PCK@{alpha}: {val.mean():.3f}")

    print("\n======== PCKh (0.5) RESULTS ========")
    for j in range(K):
        print(f"  {KP_NAMES[j]:15s}: {pckh[j]:.3f}")
    print(f"Overall PCKh@0.5: {pckh.mean():.3f}\n")

if __name__ == "__main__":
    main()
