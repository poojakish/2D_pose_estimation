#!/usr/bin/env python3
"""
convert_csv_to_coco.py
Converts a CSV like /mnt/data/2D_kpts_right.csv into COCO-format JSON with keypoints.
Usage:
    python convert_csv_to_coco.py --csv /path/to/2D_kpts_right.csv --out annotations_coco.json --ext .jpg --insert_right_suffix False
"""
import argparse, json, re, pandas as pd

def convert(csv_path, out_json, img_ext='.jpg', insert_r=False):
    df = pd.read_csv(csv_path)
    # detect frame column
    if 'Frame#' not in df.columns:
        raise RuntimeError("Expected column 'Frame#' in CSV")
    # detect keypoints
    kp_bases = sorted([re.match(r'(.+)_px$', c).group(1) for c in df.columns if re.match(r'.+_px$', c)])
    images = []; annotations = []
    img_id = 1; ann_id = 1
    for _, row in df.iterrows():
        frame = str(row['Frame#'])
        if insert_r:
            # insert '_r' before the last underscore-separated part if desired
            parts = frame.split('_')
            # naive insertion before last part
            if len(parts) >= 2:
                frame = '_'.join(parts[:-1] + ['l', parts[-1]])
            else:
                frame = frame + '_l'
        filename = frame + img_ext
        keypoints = []; xs=[]; ys=[]
        vis_count = 0
        for k in kp_bases:
            x = row.get(f"{k}_px", float('nan')); y = row.get(f"{k}_py", float('nan')); v = row.get(f"{k}_visible", 0)
            if pd.isna(x) or pd.isna(y):
                keypoints.extend([0,0,0])
            else:
                keypoints.extend([float(x), float(y), int(v if not pd.isna(v) else 0)])
                xs.append(float(x)); ys.append(float(y))
                if int(v if not pd.isna(v) else 0) > 0: vis_count += 1
        if xs and ys:
            x_min = min(xs); x_max = max(xs); y_min = min(ys); y_max = max(ys)
            bbox = [x_min, y_min, x_max - x_min, y_max - y_min]; area = bbox[2]*bbox[3]
        else:
            bbox=[0,0,0,0]; area=0
        images.append({'id':img_id, 'file_name': filename, 'width': None, 'height': None})
        annotations.append({'id':ann_id, 'image_id':img_id, 'category_id':1, 'keypoints': keypoints,
                            'num_keypoints': vis_count, 'bbox': bbox, 'area': area, 'iscrowd':0})
        img_id += 1; ann_id += 1
    coco = {'info': {'description': 'Converted from CSV'}, 'images': images, 'annotations': annotations,
            'categories':[{'id':1,'name':'person','keypoints':kp_bases,'skeleton':[]} ]}
    with open(out_json,'w') as f:
        json.dump(coco, f)
    print(f"Wrote {out_json} with {len(images)} images and {len(annotations)} annotations. Detected {len(kp_bases)} keypoints.")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True)
    p.add_argument('--out', default='annotations_coco.json')
    p.add_argument('--ext', default='.jpg')
    p.add_argument('--insert_right_suffix', dest='insert_r', action='store_true')
    args = p.parse_args()
    convert(args.csv, args.out, img_ext=args.ext, insert_r=args.insert_r)
