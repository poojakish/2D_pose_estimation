# evaluate_31kp_fixed_sigmas.py
"""
Usage:
  python evaluate_31kp_fixed_sigmas.py \
    --gt annotations_coco_filled.json \
    --pred predictions_coco_pose.json

What it does:
  - Ensures the GT categories entry has a 'keypoints' list of length K (31 here).
  - Loads GT and predictions with pycocotools.
  - Patches COCOeval.sigmas to length K (default small values) to avoid broadcasting errors.
  - Runs COCOeval (keypoints) and prints summary.

Caveat:
  - The choice of per-keypoint sigma affects OKS/AP. The script uses a reasonable default
    (0.05) for all keypoints; you can adjust them per-keypoint if you have better values.
"""

import json, os, tempfile, atexit, argparse
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# Replace with the exact 31 names from your dataset (you already provided these)
GT_KEYPOINT_NAMES = [
 "ankle_l","ankle_r","asis_l","asis_r","calf_mid_l","calf_mid_r","elbow_l","elbow_r",
 "foot_l","foot_r","hip_l","hip_r","knee_l","knee_lat_l","knee_lat_r","knee_med_l","knee_med_r",
 "knee_r","l1t12","mal_lat_l","mal_lat_r","mal_med_l","mal_med_r","pelvis",
 "shoulder_l","shoulder_r","t1c7","thigh_mid_l","thigh_mid_r","wrist_l","wrist_r"
]

def ensure_gt_categories_have_keypoints(gt_path, kp_names=GT_KEYPOINT_NAMES):
    data = json.load(open(gt_path, "r", encoding="utf-8"))
    if "categories" not in data or len(data["categories"]) == 0:
        data["categories"] = [{
            "id": 1,
            "name": "person",
            "supercategory": "person",
            "keypoints": kp_names,
            "skeleton": []
        }]
    else:
        # overwrite first category keypoints to ensure length matches GT annotations
        data["categories"][0]["keypoints"] = kp_names
        data["categories"][0]["skeleton"] = data["categories"][0].get("skeleton", [])
    # write temp fixed GT json
    fd, tmp = tempfile.mkstemp(suffix=".json", text=True)
    os.close(fd)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return tmp

def patch_cocoeval_sigmas_for_k(coco_eval, k, base_sigma=0.05):
    """
    Patch coco_eval.sigmas (and any internal variables that use sigmas) to length k.
    base_sigma can be scalar or list/array of length k.
    """
    if np.isscalar(base_sigma):
        sigmas = np.ones(k, dtype=float) * float(base_sigma)
    else:
        sigmas = np.array(base_sigma, dtype=float)
        assert sigmas.shape[0] == k, "Provided base_sigma length mismatch"

    # Common pycocotools stores default sigmas in coco_eval.sigmas or self.sigmas — patch both places.
    try:
        coco_eval.sigmas = sigmas
    except Exception:
        pass

    # Also patch internal params if present (coco_eval.params.kpt_oks_sigmas is used in some versions)
    try:
        coco_eval.params.kpt_oks_sigmas = sigmas
    except Exception:
        pass

    # Some versions compute 'vars' only during computeOks; patching sigmas above should be enough.
    return sigmas

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, help="Path to GT COCO JSON (annotations_coco_filled.json)")
    parser.add_argument("--pred", required=True, help="Path to predictions JSON (predictions_coco_pose.json)")
    parser.add_argument("--sigma", type=float, default=0.05, help="Base sigma value to use for all keypoints (default 0.05)")
    args = parser.parse_args()

    if not os.path.exists(args.gt):
        raise FileNotFoundError(args.gt)
    if not os.path.exists(args.pred):
        raise FileNotFoundError(args.pred)

    print("1) Ensuring GT category has keypoints list (K)...")
    tmp_gt = ensure_gt_categories_have_keypoints(args.gt)
    print("   Temporary fixed GT written to:", tmp_gt)

    # remove tmp file on exit
    def _cleanup():
        try:
            os.remove(tmp_gt)
            print("Removed temporary GT file:", tmp_gt)
        except Exception:
            pass
    atexit.register(_cleanup)

    print("2) Loading GT and predictions with pycocotools...")
    coco_gt = COCO(tmp_gt)
    coco_dt = coco_gt.loadRes(args.pred)

    # infer K from GT (category keypoints)
    cat_ids = coco_gt.getCatIds()
    if len(cat_ids) == 0:
        raise RuntimeError("No categories found in GT after fix.")
    cats = coco_gt.loadCats(cat_ids)
    # assume single-person category at index 0
    gt_kp_names = cats[0].get("keypoints", [])
    K = len(gt_kp_names)
    print(f"   Inferred K (GT keypoints count) = {K}")

    print("3) Preparing COCOeval and patching sigmas length to K...")
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="keypoints")
    sigs = patch_cocoeval_sigmas_for_k(coco_eval, K, base_sigma=args.sigma)
    print("   Patched sigmas shape:", sigs.shape)

    print("4) Running COCOeval.evaluate/accumulate/summarize() ...")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    print("Done.")

if __name__ == '__main__':
    main()
