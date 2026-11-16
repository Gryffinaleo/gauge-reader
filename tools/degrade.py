"""Host-side photometric degradation of a rendered synthetic dataset.

Geometry is never touched, so annotations stay valid; the applied parameters are
recorded in each annotation under ``degradation``.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def _imread(path: Path) -> np.ndarray | None:
    buf = np.fromfile(str(path), dtype=np.uint8)
    return None if buf.size == 0 else cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _imwrite(path: Path, image: np.ndarray, quality: int = 92) -> None:
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if ok:
        buf.tofile(str(path))


def _motion_blur(image: np.ndarray, rng) -> np.ndarray:
    size = rng.randint(5, 17)
    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[size // 2, :] = 1.0 / size
    angle = rng.uniform(0.0, 180.0)
    matrix = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, matrix, (size, size))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(image, -1, kernel)


def _glare(image: np.ndarray, rng) -> np.ndarray:
    height, width = image.shape[:2]
    cx = rng.uniform(0.15, 0.85) * width
    cy = rng.uniform(0.10, 0.55) * height
    radius = rng.uniform(0.06, 0.18) * max(width, height)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    strength = rng.uniform(20.0, 70.0)
    alpha = np.clip(1.0 - dist / radius, 0.0, 1.0)[..., None] ** 1.5 * strength
    return np.clip(image.astype(np.float32) + alpha, 0, 255).astype(np.uint8)


def _shadow(image: np.ndarray, rng) -> np.ndarray:
    height, width = image.shape[:2]
    y0 = int(rng.uniform(0.0, 0.7) * height)
    y1 = min(height, y0 + int(rng.uniform(0.2, 0.6) * height))
    strength = rng.uniform(0.15, 0.45)
    mask = np.ones((height, width), dtype=np.float32)
    mask[y0:y1, :] -= strength
    return np.clip(image.astype(np.float32) * mask[..., None], 0, 255).astype(np.uint8)


def _color_cast(image: np.ndarray, rng) -> np.ndarray:
    gains = np.array([rng.uniform(0.88, 1.12) for _ in range(3)], dtype=np.float32)
    return np.clip(image.astype(np.float32) * gains[None, None, :], 0, 255).astype(np.uint8)


def _vignette(image: np.ndarray, rng) -> np.ndarray:
    height, width = image.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = width / 2.0, height / 2.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    strength = rng.uniform(0.15, 0.45)
    mask = 1.0 - strength * (dist / max(cx, cy)) ** 2
    return np.clip(image.astype(np.float32) * mask[..., None], 0, 255).astype(np.uint8)


def degrade_image(image: np.ndarray, rng, config: dict, boost: float = 1.0) -> tuple[np.ndarray, dict]:
    params: dict = {}

    def probability(name: str) -> float:
        return min(1.0, float(config.get(name, 0.0)) * boost)

    if rng.random() < probability("blur"):
        sigma = rng.uniform(0.6, 2.2)
        image = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
        params["blur"] = round(sigma, 3)
    if rng.random() < probability("motion_blur"):
        image = _motion_blur(image, rng)
        params["motion_blur"] = True
    if rng.random() < probability("exposure"):
        gain = rng.uniform(0.65, 1.35)
        bias = rng.uniform(-20.0, 20.0)
        image = np.clip(image.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        params["exposure"] = [round(gain, 3), round(bias, 2)]
    if rng.random() < probability("noise"):
        sigma = rng.uniform(2.0, 12.0)
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0.0, sigma, image.shape)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        params["noise"] = round(sigma, 2)
    if rng.random() < probability("glare"):
        image = _glare(image, rng)
        params["glare"] = True
    if rng.random() < probability("shadow"):
        image = _shadow(image, rng)
        params["shadow"] = True
    if rng.random() < probability("color_cast"):
        image = _color_cast(image, rng)
        params["color_cast"] = True
    if rng.random() < probability("vignette"):
        image = _vignette(image, rng)
        params["vignette"] = True
    quality_range = config.get("jpeg_quality_range") or [45, 90]
    quality = int(rng.randint(int(quality_range[0]), int(quality_range[1])))
    if rng.random() < probability("jpeg"):
        params["jpeg"] = quality
    elif params:
        quality = int(rng.randint(70, 92))
    return image, {**params, "quality": quality}


def degrade_dataset(dataset_dir: Path, config_path: Path) -> int:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    degradation = config.get("degradation") or {}
    ood_boost = float((config.get("ood") or {}).get("degradation_boost", 1.0))
    if not degradation:
        return 0
    annotations = sorted((dataset_dir / "annotations").glob("*.json"))
    changed = 0
    for annotation_path in tqdm(annotations, desc="degrade", unit="image"):
        record = json.loads(annotation_path.read_text(encoding="utf-8"))
        image_path = dataset_dir / "images" / record["file_name"]
        image = _imread(image_path)
        if image is None:
            continue
        boost = ood_boost if record.get("split") == "ood" else 1.0
        rng = random.Random(int(record.get("seed", 0)) * 2654435761 + 17)
        degraded, params = degrade_image(image, rng, degradation, boost)
        _imwrite(image_path, degraded, quality=params["quality"])
        record["degradation"] = params
        annotation_path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        changed += 1
    return changed


def add_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("degrade-synth", help="Apply photometric degradation to rendered images")
    parser.add_argument("--dataset", default="dataset/synth", help="Generated dataset root")
    parser.add_argument("--config", default="configs/synth.json", help="Generation config")
    parser.set_defaults(func=cmd_degrade_synth)


def cmd_degrade_synth(args: argparse.Namespace) -> None:
    changed = degrade_dataset(Path(args.dataset), Path(args.config))
    print(f"[degrade-synth] processed {changed} image(s)")
