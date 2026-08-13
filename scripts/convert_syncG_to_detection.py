import json
import shutil
from pathlib import Path
from tqdm import tqdm

# ========== config ==========
SYNCG_ROOT = Path("data/SyncG-dataset")
OUTPUT_ROOT = Path("data/detection")
CLASS_ID = 0

def normalize_bbox(bbox, img_w, img_h):
    xmin, ymin, xmax, ymax = bbox
    xc = (xmin + xmax) / 2.0 / img_w
    yc = (ymin + ymax) / 2.0 / img_h
    w = (xmax - xmin) / img_w
    h = (ymax - ymin) / img_h
    xc = max(0, min(1, xc))
    yc = max(0, min(1, yc))
    w = max(0, min(1, w))
    h = max(0, min(1, h))
    return xc, yc, w, h

def convert_json_to_yolo_det(json_path, img_dir, out_label_dir, split):
    with open(json_path, 'r') as f:
        data = json.load(f)
    file_id = data['file_name']
    img_w, img_h = data['width'], data['height']
    bbox = data['dial_bbox_annotations']
    xc, yc, w, h = normalize_bbox(bbox, img_w, img_h)
    line = f"{CLASS_ID} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n"

    out_label = out_label_dir / f"{file_id}.txt"
    out_label.write_text(line)

    img_path = img_dir / f"{file_id}.jpg"
    if img_path.exists():
        dest_img = OUTPUT_ROOT / 'images' / split / f"{file_id}.jpg"
        dest_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dest_img)
    else:
        print(f"Warning: Image {img_path} not exists for annotation {json_path}")
    return file_id

def main():
    annotations_root = SYNCG_ROOT / 'annotations'
    images_root = SYNCG_ROOT / 'images'

    train_json_dir = annotations_root / 'train'
    test_json_dir = annotations_root / 'test'
    if train_json_dir.exists() and test_json_dir.exists():
        splits = [('train', train_json_dir), ('test', test_json_dir)]
        print("Using annotations/train and annotations/test subdirectories")
    else:
        dataset_root = SYNCG_ROOT.parent
        train_ids = [line.strip() for line in (dataset_root / 'train_id.txt').read_text().splitlines() if line.strip()]
        test_ids = [line.strip() for line in (dataset_root / 'test_id.txt').read_text().splitlines() if line.strip()]
        all_json = list(annotations_root.glob("*.json"))
        splits = [
            ('train', [j for j in all_json if j.stem in train_ids]),
            ('test', [j for j in all_json if j.stem in test_ids])
        ]

    for split_name, source in splits:
        out_label_dir = OUTPUT_ROOT / 'labels' / split_name
        out_label_dir.mkdir(parents=True, exist_ok=True)

        if isinstance(source, Path):
            json_files = list(source.glob("*.json"))
        else:
            json_files = source

        img_dir = images_root / split_name
        if not img_dir.exists():
            img_dir = images_root

        print(f"Processing {split_name} set, total {len(json_files)} annotations")
        for json_path in tqdm(json_files, desc=f"Converting {split_name}"):
            convert_json_to_yolo_det(json_path, img_dir, out_label_dir, split_name)

    yaml_content = f"""
path: {OUTPUT_ROOT.absolute().as_posix()}
train: images/train
val: images/test
test: images/test
nc: 1
names: ['pressure_gauge']
"""
    yaml_file = OUTPUT_ROOT / "syncG_detection.yaml"
    yaml_file.write_text(yaml_content.strip())
    print(f"Detection dataset YAML generated: {yaml_file}")

if __name__ == "__main__":
    main()