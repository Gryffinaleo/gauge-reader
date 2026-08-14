import json
import shutil
from pathlib import Path
from tqdm import tqdm

# ========== config ==========
SYNCG_ROOT = Path("data/SyncG-dataset")
OUTPUT_ROOT = Path("data/pose")
KEYPOINT_COUNT = 4
CLASS_ID = 0
VISIBILITY = 1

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

def normalize_point(pt, img_w, img_h):
    nx = max(0, min(1, pt[0] / img_w))
    ny = max(0, min(1, pt[1] / img_h))
    return nx, ny

def convert_json_to_yolo(json_path, img_dir, out_label_dir, split):
    with open(json_path, 'r') as f:
        data = json.load(f)
    file_id = data['file_name']
    img_w, img_h = data['width'], data['height']
    bbox = data['dial_bbox_annotations']
    xc, yc, w, h = normalize_bbox(bbox, img_w, img_h)

    scale_kp = None
    pointer_origin = None
    pointer_outside = None
    for item in data['keypoints_annotations']:
        if item['type'] == 'ScaleMark':
            all_kp = item['all_kp']
            if all_kp:
                start_kp = all_kp[0]
                end_kp = all_kp[-1]
        elif item['type'] == 'Pointer':
            pointer_origin = item['origin_kp']
            pointer_outside = item['outside_kp']

    if pointer_origin is None or pointer_outside is None:
        print(f"Warning: {json_path} missing Pointer information")
        return None
    if 'start_kp' not in locals() or 'end_kp' not in locals():
        print(f"Warning: {json_path} missing ScaleMark information")
        return None

    # 组装四个关键点（顺序：尖端、中心、起点、终点）
    keypoints = [pointer_outside, pointer_origin, start_kp, end_kp]
    norm_kps = []
    for kp in keypoints:
        nx, ny = normalize_point(kp, img_w, img_h)
        # norm_kps.extend([f"{nx:.6f}", f"{ny:.6f}", str(VISIBILITY)])
        norm_kps.extend([f"{nx:.6f}", f"{ny:.6f}"])

    line = f"{CLASS_ID} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f} " + " ".join(norm_kps)

    # 写入标签文件
    out_label = out_label_dir / f"{file_id}.txt"
    out_label.write_text(line + "\n")

    # 复制对应图片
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

    # 检测是否有 train/test 子目录
    train_json_dir = annotations_root / 'train'
    test_json_dir = annotations_root / 'test'
    if train_json_dir.exists() and test_json_dir.exists():
        # 模式1：直接使用子目录
        splits = [('train', train_json_dir), ('test', test_json_dir)]
        print("Using annotations/train and annotations/test subdirectories")
    else:
        # 模式2：使用 train_id.txt / test_id.txt 筛选
        dataset_root = SYNCG_ROOT.parent  # 回到 SyncG-dataset/
        train_ids = [line.strip() for line in (dataset_root / 'train_id.txt').read_text().splitlines() if line.strip()]
        test_ids = [line.strip() for line in (dataset_root / 'test_id.txt').read_text().splitlines() if line.strip()]
        all_json = list(annotations_root.glob("*.json"))
        print(f"Filtering from train_id.txt and test_id.txt, total {len(all_json)} JSON files")
        splits = [
            ('train', [j for j in all_json if j.stem in train_ids]),
            ('test', [j for j in all_json if j.stem in test_ids])
        ]

    for split_name, source in splits:
        out_label_dir = OUTPUT_ROOT / 'labels' / split_name
        out_label_dir.mkdir(parents=True, exist_ok=True)

        # 确定 JSON 列表
        if isinstance(source, Path):  # 目录
            json_files = list(source.glob("*.json"))
        else:  # 列表
            json_files = source

        img_dir = images_root / split_name
        if not img_dir.exists():
            # 如果图片没有按子目录存放，尝试直接 images_root
            img_dir = images_root

        print(f"Processing {split_name} set, total {len(json_files)} annotations")
        for json_path in tqdm(json_files, desc=f"Converting {split_name}"):
            convert_json_to_yolo(json_path, img_dir, out_label_dir, split_name)

    # 生成 dataset.yaml
    yaml_content = f"""
path: {OUTPUT_ROOT.absolute().as_posix()}
train: images/train
val: images/test
test: images/test
nc: 1
names: ['pressure_gauge']
kpt_shape: [{KEYPOINT_COUNT}, 2]
"""
    yaml_file = OUTPUT_ROOT / "syncG_pose.yaml"
    yaml_file.write_text(yaml_content.strip())
    print(f"Dataset YAML generated: {yaml_file}")

if __name__ == "__main__":
    main()