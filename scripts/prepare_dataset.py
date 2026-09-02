import argparse
import json
import random
import shutil
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description='Organize manual annotations into YOLO datasets')
    parser.add_argument('--dataset', default=str(Path('dataset')), help='dataset root')
    parser.add_argument('--out-root', default=None,
                        help='YOLO dataset output root (default: <dataset>/dataset_yolo)')
    parser.add_argument('--val-ratio', type=float, default=0.2, help='validation split ratio')
    parser.add_argument('--seed', type=int, default=42, help='random seed for split')
    return parser.parse_args()

def class_names_from(img_dir):
    classes_txt = list(img_dir.glob('classes*.txt')) + list(img_dir.parent.glob('classes*.txt'))
    if classes_txt:
        return classes_txt[0].read_text(encoding='utf-8').split()
    json_files = sorted(img_dir.glob('*.json'))
    if json_files:
        shapes = json.loads(json_files[0].read_text(encoding='utf-8'))['shapes']
        return list(dict.fromkeys(s['label'] for s in shapes))
    return []

def organize(task, img_dir, lbl_dir, out_root, val_ratio, seed):
    src_imgs = sorted(img_dir.glob('*.jpg'))
    if not src_imgs:
        raise FileNotFoundError(f'No images found in {img_dir}')
    class_names = class_names_from(img_dir)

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
            lbl = lbl_dir / (img.stem + '.txt')
            if lbl.exists():
                shutil.copy2(lbl, out_lbl / lbl.name)
            else:
                print(f'warning: missing label for {img}')
    return {k: len(v) for k, v in splits.items()}, class_names

def write_yaml(path, task, counts, class_names):
    path.write_text(
        f'# {task} dataset manual annotations\n'
        f'path: {path.parent.resolve().as_posix()}\n'
        f'train: {task}/images/train\n'
        f'val: {task}/images/val\n'
        f'nc: {len(class_names)}\n'
        f"names: {class_names}\n",
        encoding='utf-8',
    )

def main():
    args = parse_args()
    mb = Path(args.dataset)
    # YOLO 产物默认生成在数据根目录内（<dataset>/dataset_yolo），
    # 与 README 训练命令中 dataset/dataset_yolo/*.yaml 的指向保持一致
    out = Path(args.out_root) if args.out_root else mb / 'dataset_yolo'

    det_counts, det_names = organize(
        'detect', mb / 'full' / 'clock', mb / 'full' / 'labels', out, args.val_ratio, args.seed)
    write_yaml(out / 'detect.yaml', 'detect', det_counts, det_names)
    print(f'detect: {det_counts} classes={det_names} -> {out / "detect.yaml"}')

    obb_counts, obb_names = organize(
        'obb', mb / 'crops' / 'clock', mb / 'crops' / 'labels', out, args.val_ratio, args.seed)
    write_yaml(out / 'obb.yaml', 'obb', obb_counts, obb_names)
    print(f'obb: {obb_counts} classes={obb_names} -> {out / "obb.yaml"}')

if __name__ == '__main__':
    main()
