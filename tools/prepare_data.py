from __future__ import annotations
import argparse
import json
import random
import shutil
from pathlib import Path
import cv2

# LabelMe label → (task, class_id)
LABEL_TO_CLS = {
    'clock': ('detect', 0),
    'scale': ('obb', 0),
    'center': ('obb', 1),
    'pointor': ('obb', 2),
    'pointer': ('obb', 2),
}
DETECT_NAMES = ['clock']
OBB_NAMES = ['scale', 'center', 'pointer']

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--dataset', default='data', help='Dataset root directory')
    ap.add_argument('--out-root', default=None, help='YOLO output root directory (default: <dataset>/dataset_yolo)')
    ap.add_argument('--val-ratio', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=42)
    return ap.parse_args()

def rectangle_to_yolo(points, img_w, img_h):
    (x1, y1), (x2, y2) = points[0], points[1]
    cx = (x1 + x2) / 2 / img_w
    cy = (y1 + y2) / 2 / img_h
    w = abs(x2 - x1) / img_w
    h = abs(y2 - y1) / img_h
    return f'0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}'

def rotation_to_yolo(points, img_w, img_h, cls_id):
    coords = []
    for x, y in points[:4]:
        coords += [x / img_w, y / img_h]
    return str(cls_id) + ' ' + ' '.join(f'{c:.6f}' for c in coords)

def convert_json(json_path: Path, task: str) -> tuple[str, tuple[int, int]] | None:
    data = json.loads(json_path.read_text(encoding='utf-8'))
    img = cv2.imread(str(json_path.with_suffix('.jpg')))
    if img is None:
        print(f'warning: Failed to read image {json_path.with_suffix(".jpg")}')
        return None
    img_h, img_w = img.shape[:2]

    lines = []
    for shape in data.get('shapes', []):
        mapped = LABEL_TO_CLS.get(str(shape['label']).strip().lower())
        if mapped is None or mapped[0] != task:
            continue
        _, cls_id = mapped
        stype = shape.get('shape_type')
        if task == 'detect' and stype == 'rectangle':
            lines.append(rectangle_to_yolo(shape['points'], img_w, img_h))
        elif task == 'obb' and stype == 'rotation':
            lines.append(rotation_to_yolo(shape['points'], img_w, img_h, cls_id))
    return ('\n'.join(lines) + '\n', (img_w, img_h)) if lines else None

def prepare_task(task: str, img_dir: Path, out_root: Path, val_ratio: float, seed: int) -> dict:
    src_imgs = sorted(img_dir.glob('*.jpg'))
    if not src_imgs:
        raise FileNotFoundError(f'No images found in {img_dir}')

    labels: dict[Path, str] = {}
    for img_path in src_imgs:
        json_path = img_path.with_suffix('.json')
        if json_path.exists():
            converted = convert_json(json_path, task)
            if converted is not None:
                labels[img_path], _ = converted
                continue
        legacy = img_dir.parent / 'labels' / (img_path.stem + '.txt')
        if legacy.exists():
            labels[img_path] = legacy.read_text(encoding='utf-8')
        else:
            print(f'warning: {img_path.name} has no available {task} annotations, skipping')
    src_imgs = [p for p in src_imgs if p in labels]

    random.seed(seed)
    random.shuffle(src_imgs)
    n_val = max(1, int(len(src_imgs) * val_ratio))
    splits = {'train': src_imgs[n_val:], 'val': src_imgs[:n_val]}

    for split, files in splits.items():
        out_img = out_root / task / 'images' / split
        out_lbl = out_root / task / 'labels' / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        for img in files:
            shutil.copy2(img, out_img / img.name)
            (out_lbl / (img.stem + '.txt')).write_text(labels[img], encoding='utf-8')

    names = DETECT_NAMES if task == 'detect' else OBB_NAMES
    yaml_path = out_root / f'{task}.yaml'
    yaml_path.write_text(
        f'# {task} dataset (converted from LabelMe JSON)\n'
        f'path: {yaml_path.parent.resolve().as_posix()}\n'
        f'train: {task}/images/train\n'
        f'val: {task}/images/val\n'
        f'nc: {len(names)}\n'
        f'names: {names}\n',
        encoding='utf-8',
    )
    counts = {k: len(v) for k, v in splits.items()}
    print(f'{task}: {counts} classes={names} -> {yaml_path}')
    return counts

def main():
    args = parse_args()
    ds_root = Path(args.dataset)
    out = Path(args.out_root) if args.out_root else ds_root / 'dataset_yolo'
    prepare_task('detect', ds_root / 'full' / 'clock', out, args.val_ratio, args.seed)
    prepare_task('obb', ds_root / 'crops' / 'clock', out, args.val_ratio, args.seed)


if __name__ == '__main__':
    main()
