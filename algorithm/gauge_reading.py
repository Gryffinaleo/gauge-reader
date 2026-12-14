"""Analog reading with phenotype routing and independent region channels."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from algorithm.base import BranchContext
from algorithm.regions import QUANTITY_UNITS, channel_id, expected_regions, primary_quantity, unit_matches
from gauge.config import phenotype_setting
from gauge.core.types import (
    ANALOG,
    ChannelReading,
    DialDetection,
    DialReading,
    RegionDetection,
    RegionReading,
)
from gauge.stages import calibration, geometry, pointer, scale
from gauge.stages.pose import KEYPOINT_NAMES, geometry_from_keypoints, pointer_from_keypoints
from tools.net.vision import box_iou


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 2)


_REPO_ROOT = Path(__file__).resolve().parents[1]


def _weight_exists(ctx: BranchContext, key: str, phenotype: str | None = None) -> bool:
    try:
        value = phenotype_setting(ctx.cfg, key, phenotype)
    except ValueError:
        return False
    if not value:
        return False
    path = Path(str(value))
    if not path.is_absolute():
        path = _REPO_ROOT / path
    return path.is_file()


class GaugeReader:
    gauge_type = ANALOG
    branch = "gauge"

    def read(self, crop: np.ndarray, detection: DialDetection, ctx: BranchContext,
             trace: dict | None = None) -> DialReading:
        reading = DialReading(
            gauge_type=ANALOG, branch=self.branch,
            phenotype=detection.phenotype, instrument_class=detection.instrument_class,
        )
        classical = ctx.cfg.get("variant") == "classical" or ctx.cfg.get("stages.region.method") == "off"
        if classical:
            candidates = [RegionDetection(
                bbox=np.array([0.0, 0.0, float(crop.shape[1]), float(crop.shape[0])]),
                conf=1.0, crop=crop, quantity="pressure",
            )]
        else:
            try:
                region_weights = phenotype_setting(
                    ctx.cfg, "stages.region.weights", detection.phenotype)
            except ValueError as exc:
                reading.rejected = True
                reading.reason = str(exc)
                self._trace(reading, trace, [])
                return reading
            if not _weight_exists(ctx, "stages.region.weights", detection.phenotype):
                reading.rejected = True
                reading.reason = "analog region model missing"
                self._trace(reading, trace, [])
                return reading
            candidates = ctx.models.region(
                region_weights,
                names=ctx.cfg.get("stages.region.names"),
                conf=ctx.cfg.get("stages.region.conf", 0.25),
                imgsz=ctx.cfg.get("stages.region.imgsz", 1280),
                iou=ctx.cfg.get("stages.region.iou", 0.5),
                max_det=ctx.cfg.get("stages.region.max_det", 20),
            ).predict(crop)
            candidates = self._deduplicate_regions(candidates)

        expected = expected_regions(detection.phenotype)
        entries = []
        if expected:
            for quantity in expected:
                matches = [candidate for candidate in candidates if candidate.quantity == quantity]
                if len(matches) == 1:
                    entries.append((matches[0], None))
                elif not matches:
                    entries.append((None, self._rejected_region(quantity, f"missing {quantity} region")))
                else:
                    entries.append((None, self._rejected_region(
                        quantity, f"ambiguous {quantity} regions: {len(matches)}", matches[0],
                    )))
            for candidate in candidates:
                if candidate.quantity not in expected:
                    entries.append((None, self._rejected_region(
                        candidate.quantity, f"unexpected {candidate.quantity} region for {detection.phenotype}", candidate,
                    )))
        else:
            entries = [(candidate, None) for candidate in candidates]

        region_traces = []
        for candidate, rejected in entries:
            if rejected is not None:
                region = rejected
                region_trace = self._region_trace(region, {}, None)
            else:
                region, region_trace = self._read_region(crop, candidate, ctx, phenotype=detection.phenotype)
            reading.regions.append(region)
            region_traces.append(region_trace)

        quantities = [region.quantity for region in reading.regions]
        primary = primary_quantity(detection.phenotype, quantities)
        primary_region = next((region for region in reading.regions if region.quantity == primary), None)
        if primary_region is None:
            primary_region = self._rejected_region(primary or "pressure", "analog regions not found")
            reading.regions.append(primary_region)
            region_traces.append(self._region_trace(primary_region, {}, None))
        for region in reading.regions:
            region.channel.is_primary = region is primary_region
            reading.add_channel(region.channel)
        reading.geometry = primary_region.geometry
        reading.pointer = primary_region.pointer
        reading.scale_marks = primary_region.scale_marks
        reading.calibration = primary_region.calibration
        reading.rejected = primary_region.channel.rejected
        reading.reason = primary_region.channel.reason
        reading.partial = not reading.rejected and any(region.channel.rejected for region in reading.regions)
        if reading.partial:
            reading.reason = "one or more secondary channels rejected"
        self._trace(reading, trace, region_traces, primary_region)
        return reading

    def _read_region(self, crop: np.ndarray, detection: RegionDetection,
                     ctx: BranchContext, phenotype: str | None = None) -> tuple[RegionReading, dict]:
        quantity = detection.quantity
        channel = ChannelReading(
            channel_id=channel_id(quantity), quantity=quantity,
            scale_id=f"scale_{quantity}", indicator_id=f"pointer_{quantity}",
            is_primary=False,
        )
        result = RegionReading(
            region_id=f"region_{quantity}", quantity=quantity,
            bbox=np.asarray(detection.bbox, dtype=float), conf=float(detection.conf), channel=channel,
        )
        region_crop, crop_offset = self._crop_region(crop, detection.bbox, ctx)
        result.crop_offset = crop_offset
        if region_crop.size == 0:
            return self._reject_region(result, "analog region crop is empty", {}, ctx)
        timings = {}
        classical = ctx.cfg.get("variant") == "classical"
        method = ctx.cfg.get("stages.geometry.method", "ellipse_fit")
        model_key = "stages.pose.weights" if method == "pose" else "stages.obb.weights"
        if not classical and not _weight_exists(ctx, model_key, phenotype):
            return self._reject_region(
                result, f"{model_key} missing for phenotype {phenotype or 'unknown'}", timings, ctx)
        if not classical and method == "pose" and _weight_exists(ctx, "stages.pose.weights", phenotype):
            t0 = time.perf_counter()
            prediction = ctx.models.pose(
                phenotype_setting(ctx.cfg, "stages.pose.weights", phenotype),
                conf=ctx.cfg.get("stages.pose.conf", 0.25),
                imgsz=ctx.cfg.get("stages.pose.imgsz", 1280),
            ).predict_details(region_crop)
            timings["pose_ms"] = _elapsed_ms(t0)
            points = prediction.points
            dial_geometry = pointer_pose = None
            if points is not None:
                named = {
                    name: np.asarray(points[index], dtype=float)
                    for index, name in enumerate(KEYPOINT_NAMES) if index < len(points)
                }
                pointer_conf = prediction.confidence
                keypoint_conf = prediction.keypoint_confidence
                if keypoint_conf is not None and len(keypoint_conf) >= 3:
                    pointer_conf = float(np.mean(keypoint_conf[1:3]))
                dial_geometry = geometry_from_keypoints(named)
                pointer_pose = pointer_from_keypoints(named, confidence=pointer_conf)
            if dial_geometry is None and ctx.cfg.get("stages.pose.geometry_fallback", True):
                t0 = time.perf_counter()
                dial_geometry = geometry.run_geometry(region_crop, [], ctx.cfg)
                timings["geometry_fallback_ms"] = _elapsed_ms(t0)
            if pointer_pose is None and dial_geometry is not None:
                t0 = time.perf_counter()
                pointer_pose = pointer.run_pointer(region_crop, [], dial_geometry, ctx.cfg)
                timings["pointer_fallback_ms"] = _elapsed_ms(t0)
        else:
            obb_boxes = []
            if not classical and _weight_exists(ctx, "stages.obb.weights", phenotype):
                t0 = time.perf_counter()
                obb_boxes = ctx.models.obb(
                    phenotype_setting(ctx.cfg, "stages.obb.weights", phenotype),
                    conf=ctx.cfg.get("stages.obb.conf", 0.25),
                    imgsz=ctx.cfg.get("stages.obb.imgsz", 1280),
                ).predict(region_crop)
                timings["obb_ms"] = _elapsed_ms(t0)
            t0 = time.perf_counter()
            dial_geometry = geometry.run_geometry(region_crop, obb_boxes, ctx.cfg)
            timings["geometry_ms"] = _elapsed_ms(t0)
            pointer_pose = None
            if dial_geometry is not None:
                t0 = time.perf_counter()
                pointer_pose = pointer.run_pointer(region_crop, obb_boxes, dial_geometry, ctx.cfg)
                timings["pointer_ms"] = _elapsed_ms(t0)

        result.geometry = dial_geometry
        if dial_geometry is None:
            return self._reject_region(result, "Failed to compute geometry", timings, ctx)
        result.pointer = pointer_pose
        if pointer_pose is None:
            return self._reject_region(result, "Failed to locate pointer", timings, ctx)

        scale_trace = {}
        t0 = time.perf_counter()
        try:
            marks, _source, unit = scale.run_scale_labels(
                region_crop, dial_geometry, ctx.cfg, ctx.registry, ctx.models, trace=scale_trace,
                phenotype=phenotype,
                unit_vocabulary=QUANTITY_UNITS.get(quantity),
            )
        except (ValueError, FileNotFoundError) as exc:
            return self._reject_region(result, str(exc), timings, ctx, scale_trace)
        timings["scale_ms"] = _elapsed_ms(t0)
        result.scale_marks = marks
        if not marks:
            return self._reject_region(result, "Failed to recognize scale marks", timings, ctx, scale_trace)
        if unit is None and (
            ctx.cfg.get("stages.scale.engine") == "none"
            or ctx.cfg.get("stages.calibration.scale_source") == "registry"
        ):
            entry = ctx.registry.get(ctx.cfg.get("stages.registry.entry", "default"))
            unit = entry.get("unit") if entry else None
        if not unit_matches(quantity, unit):
            return self._reject_region(
                result, f"{quantity} unit missing or incompatible: {unit or 'none'}", timings, ctx, scale_trace,
            )

        t0 = time.perf_counter()
        calibration_result, value, reason = calibration.run_calibration(
            pointer_pose, marks, ctx.cfg, dial_geometry,
        )
        timings["calibration_ms"] = _elapsed_ms(t0)
        result.calibration = calibration_result
        if value is None:
            return self._reject_region(result, reason, timings, ctx, scale_trace)
        channel.value = float(value)
        channel.unit = unit
        channel.conf = float(pointer_pose.conf)
        return result, self._region_trace(result, timings, scale_trace)

    @staticmethod
    def _deduplicate_regions(candidates):
        kept = []
        for candidate in sorted(candidates, key=lambda item: float(item.conf), reverse=True):
            if any(candidate.quantity == other.quantity and box_iou(candidate.bbox, other.bbox) >= 0.85
                   for other in kept):
                continue
            kept.append(candidate)
        return kept

    @staticmethod
    def _crop_region(crop: np.ndarray, bbox: np.ndarray, ctx: BranchContext) -> tuple[np.ndarray, tuple]:
        height, width = crop.shape[:2]
        x1, y1, x2, y2 = (float(value) for value in bbox)
        margin = float(ctx.cfg.get("stages.region.crop_margin", 0.02))
        pad_x, pad_y = (x2 - x1) * margin, (y2 - y1) * margin
        left = max(0, int(round(x1 - pad_x)))
        top = max(0, int(round(y1 - pad_y)))
        right = min(width, int(round(x2 + pad_x)))
        bottom = min(height, int(round(y2 + pad_y)))
        return crop[top:bottom, left:right].copy(), (float(left), float(top))

    @staticmethod
    def _rejected_region(quantity: str, reason: str,
                         detection: RegionDetection | None = None) -> RegionReading:
        bbox = np.zeros(4, dtype=float) if detection is None else np.asarray(detection.bbox, dtype=float)
        channel = ChannelReading(
            channel_id=channel_id(quantity), quantity=quantity,
            scale_id=f"scale_{quantity}", indicator_id=f"pointer_{quantity}",
            rejected=True, reason=reason, is_primary=False,
        )
        return RegionReading(
            region_id=f"region_{quantity}", quantity=quantity, bbox=bbox,
            conf=0.0 if detection is None else float(detection.conf), channel=channel,
        )

    def _reject_region(self, result: RegionReading, reason: str, timings: dict,
                       ctx: BranchContext, scale_trace: dict | None = None) -> tuple[RegionReading, dict]:
        result.channel.rejected = True
        result.channel.reason = reason
        return result, self._region_trace(result, timings, scale_trace)

    @staticmethod
    def _region_trace(region: RegionReading, timings: dict, scale_trace: dict | None) -> dict:
        geometry = region.geometry
        pointer_pose = region.pointer
        payload = {
            "region_id": region.region_id,
            "quantity": region.quantity,
            "bbox": [float(value) for value in region.bbox],
            "region_conf": float(region.conf),
            "timings": timings,
            "geometry": None if geometry is None else {
                "method": geometry.method, "radius": round(float(geometry.radius), 2),
                "ticks": len(geometry.ticks), "center": [round(float(v), 2) for v in geometry.center],
            },
            "pointer": None if pointer_pose is None else {
                "method": pointer_pose.method, "angle_deg": round(float(pointer_pose.angle_deg), 2),
                "conf": round(float(pointer_pose.conf), 3),
            },
            "rejected": bool(region.channel.rejected),
            "reason": region.channel.reason,
            "value": region.channel.value,
            "unit": region.channel.unit,
        }
        if scale_trace is not None:
            payload["scale"] = scale_trace
        if region.calibration is not None:
            payload["calibration"] = {
                "source": region.calibration.source,
                "max_residual": round(float(region.calibration.max_residual), 4),
                "inliers": len(region.calibration.pairs),
            }
        return payload

    @staticmethod
    def _trace(reading: DialReading, trace: dict | None, regions: list[dict],
               primary: RegionReading | None = None) -> None:
        if trace is None:
            return
        if primary is not None:
            primary_trace = next((item for item in regions if item.get("region_id") == primary.region_id), None)
            trace.update(primary_trace or GaugeReader._region_trace(primary, {}, None))
        trace["regions"] = regions
        trace["rejected"] = bool(reading.rejected)
        trace["reason"] = reading.reason
        trace["value"] = reading.value
        trace["unit"] = reading.unit
