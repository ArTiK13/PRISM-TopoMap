#!/usr/bin/env python3
"""GT-free, shadow-only LiDAR stationarity evidence.

Transforms passed to :meth:`update` map the *current* LiDAR cloud into the
previous cloud frame (T_previous_current).  The class never edits a trajectory
or map; callers may log ``recommended_relative_transform`` for offline review.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree


class State(str, Enum):
    UNKNOWN = "UNKNOWN"
    MOVING = "MOVING"
    STOP_CANDIDATE = "STOP_CANDIDATE"
    STOP_CONFIRMED = "STOP_CONFIRMED"


@dataclass
class GuardConfig:
    # Provisional callback-compatible values. The full07 processed callback
    # gaps are being audited; 2 s is a hard continuity break, not a stop timer.
    max_gap_s: float = 2.0
    confirm_span_s: float = 2.0
    min_points: int = 5000
    max_points: int = 4096
    min_azimuth_sectors: int = 6
    azimuth_sectors: int = 8
    min_spatial_voxels: int = 20
    voxel_m: float = 2.0
    max_fit_points: int = 1800
    max_correspondence_m: float = 2.0
    trim_fraction: float = 0.80
    min_fit_inliers: int = 250
    min_fit_inlier_fraction: float = 0.35
    max_stationary_translation_m: float = 0.12
    max_stationary_rotation_deg: float = 0.50
    max_confirmed_endpoint_translation_m: float = 0.05
    max_confirmed_endpoint_rotation_deg: float = 0.25
    min_proposed_translation_m: float = 0.35
    min_proposed_rotation_deg: float = 1.0
    min_cost_advantage_m: float = 0.08
    min_cost_advantage_ratio: float = 1.35
    min_observability_ratio_xy: float = 0.10
    min_observability_ratio_xy_yaw: float = 0.015
    min_non_ground_normals: int = 80
    max_normal_vertical_abs: float = 0.85
    # Keep enough actual callbacks to span confirm_span_s plus one permitted
    # max_gap_s boundary on either side. The anchor age limit itself is
    # confirm_span_s + max_gap_s; the extra boundary only preserves history.
    rolling_history_max_frames: int = 128
    rolling_endpoint_min_scans: int = 3


def _as_transform(value: np.ndarray) -> np.ndarray:
    t = np.asarray(value, dtype=np.float64)
    if t.shape == (3, 3):
        out = np.eye(4, dtype=np.float64)
        out[:2, :2] = t[:2, :2]
        out[:2, 3] = t[:2, 2]
        if not np.allclose(t[2], [0, 0, 1], atol=1e-6):
            raise ValueError("2D transform must have final row [0, 0, 1]")
        return out
    if t.shape != (4, 4) or not np.all(np.isfinite(t)):
        raise ValueError("proposed transform must be finite 3x3 SE(2) or 4x4 SE(3)")
    if not np.allclose(t[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("4x4 transform must have final row [0, 0, 0, 1]")
    return t


def _pose_delta(t: np.ndarray) -> Tuple[float, float]:
    translation = float(np.linalg.norm(t[:3, 3]))
    cosine = np.clip((np.trace(t[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
    angle = math.degrees(math.acos(float(cosine)))
    return translation, angle


def _apply(points: np.ndarray, t: np.ndarray) -> np.ndarray:
    return points @ t[:3, :3].T + t[:3, 3]


def _rigid_fit(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Least-squares rigid transform mapping paired source to target."""
    a = source.mean(axis=0)
    b = target.mean(axis=0)
    covariance = (source - a).T @ (target - b)
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = b - rotation @ a
    return out


def _compose(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return left @ right


def _sample(points: np.ndarray, maximum: int) -> np.ndarray:
    if len(points) <= maximum:
        return points
    # Deterministic stride sample; avoid RNG and preserve reproducibility.
    return points[np.linspace(0, len(points) - 1, maximum, dtype=np.int64)]


def _cloud_quality(points: np.ndarray, cfg: GuardConfig) -> Dict[str, object]:
    azimuth = np.arctan2(points[:, 1], points[:, 0])
    sector_ids = np.floor((azimuth + np.pi) * cfg.azimuth_sectors / (2 * np.pi)).astype(int)
    sector_ids = np.clip(sector_ids, 0, cfg.azimuth_sectors - 1)
    occupied_sectors = np.unique(sector_ids)
    voxel_ids = np.floor(points / cfg.voxel_m).astype(np.int64)
    spatial_voxels = len(np.unique(voxel_ids, axis=0))

    # A small sample of local plane normals gives a cheap directional
    # observability check. z is the sensor up axis in this Ouster contract;
    # near-horizontal planes (ground/roof) are excluded from non-ground support.
    normal_points = _sample(points, min(1100, max(500, len(points) // 4)))
    tree = cKDTree(points)
    _, indices = tree.query(normal_points, k=min(12, len(points)), workers=1)
    normals = []
    normal_positions = []
    normal_sectors = []
    for point, neighbors in zip(normal_points, indices):
        local = points[np.asarray(neighbors, dtype=np.int64)]
        centered = local - local.mean(axis=0)
        covariance = centered.T @ centered / max(len(local), 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        scale = max(float(eigenvalues[-1]), 1e-9)
        if eigenvalues[0] / scale > 0.15:
            continue
        normal = eigenvectors[:, 0]
        if abs(float(normal[2])) >= cfg.max_normal_vertical_abs:
            continue
        normals.append(normal)
        normal_positions.append(point)
        angle = math.atan2(float(point[1]), float(point[0]))
        normal_sectors.append(min(cfg.azimuth_sectors - 1,
                                  int((angle + math.pi) * cfg.azimuth_sectors / (2 * math.pi))))

    if normals:
        n = np.asarray(normals)
        horizontal = n[:, :2]
        normal_cov = horizontal.T @ horizontal / len(horizontal)
        eig = np.linalg.eigvalsh(normal_cov)
        xy_ratio = float(eig[0] / max(eig[-1], 1e-9))
        normal_points_xy = np.asarray(normal_positions)[:, :2]
        # Dimensionless point-to-plane information for [x, y, yaw], with yaw
        # scaled by the scan's median horizontal radius.
        radius = max(float(np.median(np.linalg.norm(normal_points_xy, axis=1))), 1.0)
        yaw_jacobian = ((-n[:, 0] * normal_points_xy[:, 1] +
                         n[:, 1] * normal_points_xy[:, 0]) / radius)
        j = np.column_stack((n[:, 0], n[:, 1], yaw_jacobian))
        info_eig = np.linalg.eigvalsh(j.T @ j / len(j))
        xy_yaw_ratio = float(info_eig[0] / max(info_eig[-1], 1e-9))
        normal_sector_count = len(set(normal_sectors))
    else:
        xy_ratio = 0.0
        xy_yaw_ratio = 0.0
        normal_sector_count = 0
    observable = (len(normals) >= cfg.min_non_ground_normals and
                  normal_sector_count >= 4 and
                  xy_ratio >= cfg.min_observability_ratio_xy and
                  xy_yaw_ratio >= cfg.min_observability_ratio_xy_yaw)
    return {
        "point_count": int(len(points)),
        "azimuth_sector_count": int(len(occupied_sectors)),
        "spatial_voxel_count": int(spatial_voxels),
        "non_ground_normal_count": int(len(normals)),
        "non_ground_normal_sector_count": int(normal_sector_count),
        "horizontal_normal_eigenvalue_ratio": xy_ratio,
        "horizontal_xy_yaw_information_ratio": xy_yaw_ratio,
        "directionally_observable_xy": bool(observable),
    }


def _nearest_cost(source: np.ndarray, target_tree: cKDTree) -> Dict[str, float]:
    d = target_tree.query(source, k=1, workers=1)[0]
    clipped = np.minimum(d, 2.0)
    return {
        "median_m": float(np.median(d)),
        "p80_m": float(np.quantile(d, 0.80)),
        "trimmed_mean_m": float(np.mean(np.sort(clipped)[:max(1, int(.8 * len(clipped)))])),
        "inlier_fraction_0_30m": float(np.mean(d <= .30)),
        "inlier_fraction_0_75m": float(np.mean(d <= .75)),
    }


def _icp(source: np.ndarray, target: np.ndarray, initial: np.ndarray,
         cfg: GuardConfig) -> Tuple[np.ndarray, Dict[str, float], List[float]]:
    """Robust point-to-point ICP, returning source-to-target transform."""
    target_tree = cKDTree(target)
    transform = initial.copy()
    for _ in range(8):
        placed = _apply(source, transform)
        distances, indices = target_tree.query(placed, k=1, workers=1)
        good = np.flatnonzero(distances <= cfg.max_correspondence_m)
        if len(good) < cfg.min_fit_inliers:
            break
        keep = good[np.argsort(distances[good])[:max(cfg.min_fit_inliers,
                                                     int(cfg.trim_fraction * len(good)))]]
        delta = _rigid_fit(placed[keep], target[indices[keep]])
        transform = delta @ transform
        if np.linalg.norm(delta[:3, 3]) < 1e-4 and _pose_delta(delta)[1] < 1e-3:
            break
    final = _apply(source, transform)
    distances, _ = target_tree.query(final, k=1, workers=1)
    good = distances <= cfg.max_correspondence_m
    count = int(np.count_nonzero(good))
    fit = {
        "median_m": float(np.median(distances)),
        "p80_m": float(np.quantile(distances, .80)),
        "trimmed_mean_m": float(np.mean(np.sort(np.minimum(distances, 2.0))[
            :max(1, int(.8 * len(distances)))])),
        "inlier_count": count,
        "inlier_fraction": float(count / max(len(distances), 1)),
    }
    # Costs by held-out azimuth sectors prevent a single façade from deciding.
    az = np.arctan2(source[:, 1], source[:, 0])
    sector = np.floor((az + np.pi) * cfg.azimuth_sectors / (2 * np.pi)).astype(int)
    sector = np.clip(sector, 0, cfg.azimuth_sectors - 1)
    sector_costs = []
    for idx in range(cfg.azimuth_sectors):
        mask = sector == idx
        if np.count_nonzero(mask) < 20:
            continue
        sector_costs.append(float(np.median(distances[mask])))
    return transform, fit, sector_costs


def _fit_pair(previous: np.ndarray, current: np.ndarray, proposed: np.ndarray,
              cfg: GuardConfig, previous_raw: Optional[np.ndarray] = None,
              current_raw: Optional[np.ndarray] = None) -> Dict[str, object]:
    target = _sample(previous, cfg.max_fit_points)
    source = _sample(current, cfg.max_fit_points)
    target_fit, target_validation = target[::2], target[1::2]
    source_fit, source_validation = source[::2], source[1::2]
    identity = np.eye(4)
    validation_tree = cKDTree(target_validation)
    identity_cost = _nearest_cost(source_validation, validation_tree)
    proposed_cost = _nearest_cost(_apply(source_validation, proposed), validation_tree)
    fits = []
    # Independent identity and proposed initializations reduce dependence on
    # any one odometry hypothesis; neither is treated as a trusted map pose.
    for initial in (identity, proposed):
        t, fit, sectors = _icp(source_fit, target_fit, initial, cfg)
        fits.append((fit["trimmed_mean_m"], t, fit, sectors))
    _, fit_t, fit, sector_costs = min(fits, key=lambda row: row[0])
    fit_translation, fit_rotation = _pose_delta(fit_t)
    beam_fit = None
    if previous_raw is not None and current_raw is not None:
        beam_fit = _same_beam_fit(previous_raw, current_raw, cfg)
    proposed_translation, proposed_rotation = _pose_delta(proposed)
    advantage = proposed_cost["trimmed_mean_m"] - identity_cost["trimmed_mean_m"]
    ratio = proposed_cost["trimmed_mean_m"] / max(identity_cost["trimmed_mean_m"], .01)
    identity_distances = validation_tree.query(source_validation, k=1, workers=1)[0]
    proposed_distances = validation_tree.query(_apply(source_validation, proposed), k=1, workers=1)[0]
    az = np.arctan2(source_validation[:, 1], source_validation[:, 0])
    sector_ids = np.floor((az + np.pi) * cfg.azimuth_sectors / (2 * np.pi)).astype(int)
    sector_ids = np.clip(sector_ids, 0, cfg.azimuth_sectors - 1)
    sector_advantages = []
    for sector_id in range(cfg.azimuth_sectors):
        mask = sector_ids == sector_id
        if np.count_nonzero(mask) >= 20:
            sector_advantages.append(float(np.median(proposed_distances[mask]) -
                                           np.median(identity_distances[mask])))
    heldout_preference = (sum(c >= .03 for c in sector_advantages)
                          / max(len(sector_advantages), 1))
    fit_good = (fit["inlier_count"] >= cfg.min_fit_inliers and
                fit["inlier_fraction"] >= cfg.min_fit_inlier_fraction)
    proposal_rejected = (advantage >= cfg.min_cost_advantage_m and
                         ratio >= cfg.min_cost_advantage_ratio and
                         heldout_preference >= .60)
    near_identity = bool(beam_fit and beam_fit.get("good") and
                         beam_fit["translation_m"] <= cfg.max_stationary_translation_m and
                         beam_fit["rotation_deg"] <= cfg.max_stationary_rotation_deg and
                         beam_fit["validation_median_m"] <= .04 and
                         beam_fit["validation_p90_m"] <= .20)
    strong_proposed_motion = (proposed_translation >= cfg.min_proposed_translation_m or
                              proposed_rotation >= cfg.min_proposed_rotation_deg)
    return {
        "identity_cost": identity_cost,
        "proposed_cost": proposed_cost,
        "identity_beats_proposed_by_m": float(advantage),
        "identity_to_proposed_cost_ratio": float(ratio),
        "heldout_sector_preference_fraction": float(heldout_preference),
        "heldout_sector_identity_advantage_m": sector_advantages,
        "independent_fit_transform_current_to_previous": fit_t.tolist(),
        "independent_fit_translation_m": float(fit_translation),
        "independent_fit_rotation_deg": float(fit_rotation),
        "same_beam_fit": beam_fit,
        "fit": fit,
        "fit_sector_median_costs_m": sector_costs,
        "fit_good": bool(fit_good),
        "proposal_rejected": bool(proposal_rejected),
        "near_identity_fit": bool(near_identity),
        "strong_proposed_motion": bool(strong_proposed_motion),
        "recommended_relative_transform": (beam_fit["transform_current_to_previous"]
                                           if near_identity else fit_t.tolist()),
        "replace_candidate_increment": bool(fit_good and proposal_rejected and near_identity),
    }


def _same_beam_fit(previous_raw: np.ndarray, current_raw: np.ndarray,
                   cfg: GuardConfig) -> Dict[str, object]:
    """Robust paired-index fit, validated on disjoint beam indices.

    This assumes both clouds preserve organized beam ordering. Shape changes or
    insufficient jointly valid beams disable this cue. It is never sufficient
    by itself: directional observability and held-out geometric costs still gate.
    """
    previous = np.asarray(previous_raw, dtype=np.float64).reshape(-1, 3)
    current = np.asarray(current_raw, dtype=np.float64).reshape(-1, 3)
    if previous.shape != current.shape:
        return {"good": False, "reason": "beam_layout_shape_changed"}
    idx = np.arange(len(previous), dtype=np.int64)
    pr = np.linalg.norm(previous, axis=1)
    cr = np.linalg.norm(current, axis=1)
    valid = (np.all(np.isfinite(previous), axis=1) & np.all(np.isfinite(current), axis=1) &
             (pr >= 1.0) & (pr <= 100.0) & (cr >= 1.0) & (cr <= 100.0))
    fit_idx = idx[valid & ((idx % 2) == 0)]
    validation_idx = idx[valid & ((idx % 2) == 1)]
    if min(len(fit_idx), len(validation_idx)) < cfg.min_fit_inliers:
        return {"good": False, "reason": "too_few_common_valid_beams",
                "fit_beam_count": int(len(fit_idx)),
                "validation_beam_count": int(len(validation_idx))}
    fit_idx = _sample(fit_idx, 12000)
    source, target = current[fit_idx], previous[fit_idx]
    transform = _rigid_fit(source, target)
    inliers = np.ones(len(source), dtype=bool)
    for _ in range(5):
        residual = np.linalg.norm(_apply(source, transform) - target, axis=1)
        median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median)))
        cutoff = min(.50, max(.08, median + 3.0 * 1.4826 * mad))
        inliers = residual <= cutoff
        if np.count_nonzero(inliers) < cfg.min_fit_inliers:
            break
        transform = _rigid_fit(source[inliers], target[inliers])
    validation_idx = _sample(validation_idx, 12000)
    validation_residual = np.linalg.norm(
        _apply(current[validation_idx], transform) - previous[validation_idx], axis=1)
    translation, rotation = _pose_delta(transform)
    median = float(np.median(validation_residual))
    p90 = float(np.quantile(validation_residual, .90))
    inlier_count = int(np.count_nonzero(inliers))
    inlier_fraction = float(np.mean(inliers))
    good = (inlier_count >= cfg.min_fit_inliers and
            inlier_fraction >= cfg.min_fit_inlier_fraction and median <= .25 and p90 <= .75)
    return {
        "good": bool(good), "transform_current_to_previous": transform.tolist(),
        "translation_m": float(translation), "rotation_deg": float(rotation),
        "fit_beam_count": int(len(fit_idx)),
        "validation_beam_count": int(len(validation_idx)),
        "fit_inlier_count": inlier_count, "fit_inlier_fraction": inlier_fraction,
        "validation_median_m": median, "validation_p90_m": p90,
    }


class LidarStationaryGuard:
    """Bounded shadow evaluator; outputs evidence and a local-fit suggestion."""

    def __init__(self, config: Optional[GuardConfig] = None):
        self.config = config or GuardConfig()
        self._window: List[Tuple[float, np.ndarray, np.ndarray]] = []
        self._anchor: Optional[Tuple[float, np.ndarray, np.ndarray]] = None
        self._since_candidate: Optional[float] = None
        self._latched = False
        self._anchor_to_current: Optional[np.ndarray] = None
        self._last_stamp: Optional[float] = None
        self._last_scan_digest: Optional[str] = None
        self._last_result: Dict[str, object] = {}
        # (stamp, sampled cloud, raw cloud, original proposed delta, digest).
        # Deltas are never rewritten from replacement suggestions.
        self._raw_history: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray, str]] = []

    def reset(self) -> None:
        self._window = []
        self._anchor = None
        self._since_candidate = None
        self._latched = False
        self._anchor_to_current = None
        self._last_stamp = None
        self._last_scan_digest = None
        self._last_result = {}
        self._raw_history = []

    def _append_raw_history(self, stamp: float, points: np.ndarray,
                            raw_points: np.ndarray, proposed: np.ndarray,
                            scan_digest: str) -> None:
        self._raw_history.append((stamp, points, raw_points, proposed.copy(), scan_digest))
        endpoint_max_age = self.config.confirm_span_s + self.config.max_gap_s
        history_max_age = endpoint_max_age + self.config.max_gap_s
        while (self._raw_history and
               stamp - self._raw_history[0][0] > history_max_age):
            self._raw_history.pop(0)
        max_frames = max(128, int(self.config.rolling_history_max_frames))
        while len(self._raw_history) > max_frames:
            self._raw_history.pop(0)

    def _rolling_endpoint(self, stamp: float):
        """Fit the freshest admissible raw-cloud endpoint using original deltas."""
        cfg = self.config
        minimum_age = float(cfg.confirm_span_s)
        maximum_age = float(cfg.confirm_span_s + cfg.max_gap_s)
        history = self._raw_history
        if not history or abs(history[-1][0] - stamp) > 1e-9:
            return None, {'available': False, 'reason': 'current_cloud_not_in_history'}

        anchor_indices = []
        for idx, sample in enumerate(history[:-1]):
            age = float(stamp - sample[0])
            if not (minimum_age <= age <= maximum_age):
                continue
            segment = history[idx:]
            if len(segment) < int(cfg.rolling_endpoint_min_scans):
                continue
            if len({row[4] for row in segment}) != len(segment):
                continue
            gaps = np.diff([row[0] for row in segment])
            if (len(gaps) == 0 or np.any(gaps <= 0.0) or
                    np.any(gaps > cfg.max_gap_s)):
                continue
            anchor_indices.append(idx)
        if not anchor_indices:
            return None, {
                'available': False,
                'reason': 'no_admissible_anchor',
                'minimum_age_s': minimum_age,
                'maximum_age_s': maximum_age,
                'minimum_contiguous_scans': int(cfg.rolling_endpoint_min_scans),
                'history_count': len(history),
                'history_age_s': (None if not history else float(stamp - history[0][0])),
            }

        # Prefer the newest actual scan that still supplies a full independent
        # endpoint, avoiding an anchor that grows stale as the latch rolls.
        anchor_idx = max(anchor_indices)
        segment = history[anchor_idx:]
        cumulative_original_delta = np.eye(4, dtype=np.float64)
        for sample in segment[1:]:
            cumulative_original_delta = cumulative_original_delta @ sample[3]
        anchor = segment[0]
        current = segment[-1]
        endpoint = _fit_pair(anchor[1], current[1], cumulative_original_delta,
                             cfg, anchor[2], current[2])
        info = {
            'available': True,
            'reason': 'fresh_contiguous_raw_endpoint',
            'anchor_stamp_s': float(anchor[0]),
            'current_stamp_s': float(current[0]),
            'anchor_age_s': float(stamp - anchor[0]),
            'minimum_age_s': minimum_age,
            'maximum_age_s': maximum_age,
            'contiguous_scan_count': len(segment),
            'cumulative_original_input_delta': cumulative_original_delta.tolist(),
        }
        return endpoint, info

    def update(self, xyz: np.ndarray, stamp: float,
               proposed_current_to_previous: np.ndarray) -> Dict[str, object]:
        cfg = self.config
        stamp = float(stamp)
        proposed = _as_transform(proposed_current_to_previous)
        raw_points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        scan_digest = hashlib.sha256(np.ascontiguousarray(raw_points).tobytes()).hexdigest()
        points = raw_points
        valid = np.all(np.isfinite(points), axis=1)
        ranges = np.linalg.norm(points, axis=1)
        points = points[valid & (ranges >= 1.0) & (ranges <= 100.0)]
        raw_valid_point_count = int(len(points))
        if raw_valid_point_count < cfg.min_points:
            if self._last_stamp is not None and stamp - self._last_stamp > cfg.max_gap_s:
                gap_invalidated = True
            else:
                gap_invalidated = False
            self.reset()
            self._last_stamp = stamp
            return self._result(State.UNKNOWN, stamp, "insufficient_valid_points",
                                gap_invalidated=gap_invalidated,
                                raw_valid_point_count=raw_valid_point_count)
        points = _sample(points, cfg.max_points)

        if self._last_stamp is not None and (stamp <= self._last_stamp or
                                             stamp - self._last_stamp > cfg.max_gap_s):
            self.reset()
            gap_invalidated = True
        else:
            gap_invalidated = False
        if self._last_scan_digest == scan_digest:
            self.reset()
            self._last_stamp = stamp
            self._last_scan_digest = scan_digest
            return self._result(State.UNKNOWN, stamp, "exact_duplicate_scan_payload",
                                gap_invalidated=gap_invalidated,
                                identical_scan_payload=True,
                                raw_valid_point_count=raw_valid_point_count)
        self._last_stamp = stamp
        self._last_scan_digest = scan_digest

        quality = _cloud_quality(points, cfg)
        quality_ok = (quality["azimuth_sector_count"] >= cfg.min_azimuth_sectors and
                      quality["spatial_voxel_count"] >= cfg.min_spatial_voxels and
                      quality["directionally_observable_xy"])
        if not quality_ok:
            # Do not let a future endpoint bridge an interval with unusable
            # geometry. The next valid scan starts a fresh rolling history.
            self._window = []
            self._raw_history = []
            self._anchor = None
            self._since_candidate = None
            self._anchor_to_current = None
            self._latched = False
            return self._result(
                State.UNKNOWN, stamp, "current_geometry_unusable",
                quality=quality, pair=None, endpoint=None,
                rolling_endpoint={"available": False,
                                  "reason": "reset_on_quality_loss"},
                gap_invalidated=gap_invalidated,
                candidate_age_s=None, confirmation_latency_s=None,
                latched=False, identical_scan_payload=False,
                raw_valid_point_count=raw_valid_point_count)

        self._append_raw_history(stamp, points, raw_points, proposed, scan_digest)
        self._window.append((stamp, points, raw_points))
        while len(self._window) > 12 or (self._window and
              stamp - self._window[0][0] > cfg.confirm_span_s + 0.75):
            self._window.pop(0)

        pair = None
        endpoint = None
        endpoint_info = {"available": False, "reason": "no_active_candidate"}
        if self._window and len(self._window) >= 2:
            prev_stamp, prev, prev_raw = self._window[-2]
            if stamp - prev_stamp <= cfg.max_gap_s:
                pair = _fit_pair(prev, points, proposed, cfg, prev_raw, raw_points)
        state = State.UNKNOWN
        reason = "insufficient_geometry_or_pair"
        if pair and quality_ok and pair["fit_good"]:
            proposed_motion = pair["strong_proposed_motion"]
            beam_fit = pair.get("same_beam_fit") or {}
            proposed_better = (pair["identity_beats_proposed_by_m"] <= -cfg.min_cost_advantage_m and
                               pair["identity_to_proposed_cost_ratio"] <= 1.0 / cfg.min_cost_advantage_ratio)
            credible_beam_motion = (beam_fit.get("good") and
                                    (beam_fit.get("translation_m", 0.0) >
                                     cfg.max_stationary_translation_m or
                                     beam_fit.get("rotation_deg", 0.0) >
                                     cfg.max_stationary_rotation_deg))
            beam_motion_dispersion = (
                beam_fit.get("validation_median_m", 0.0) > .035 and
                beam_fit.get("validation_p90_m", 0.0) > .35)
            if credible_beam_motion or beam_motion_dispersion or proposed_better:
                state = State.MOVING
                reason = "observable_lidar_motion"
                self._since_candidate = None
                self._latched = False
                self._anchor = None
            elif proposed_motion and pair["proposal_rejected"] and pair["near_identity_fit"]:
                state = State.STOP_CANDIDATE
                reason = "near_identity_lidar_fit_rejects_proposed_increment"
                if self._since_candidate is None:
                    self._since_candidate = stamp
                    self._anchor = (prev_stamp, prev, prev_raw)
                    self._anchor_to_current = proposed.copy()
            else:
                state = State.UNKNOWN
                reason = "no_validated_stop_or_motion_evidence"
                # Keep an active candidate across inconclusive, usable pairs,
                # but only a fresh rolling endpoint can confirm it.

        rolling_confirmed = False
        if state == State.MOVING:
            # A credible moving pair breaks quiet continuity. Keep only the
            # current frame as the start of any future, independent interval.
            self._anchor = None
            self._since_candidate = None
            self._anchor_to_current = None
            self._latched = False
            self._raw_history = [self._raw_history[-1]]
            endpoint_info = {"available": False,
                             "reason": "reset_on_credible_motion"}
        else:
            self._latched = False
            if self._anchor_to_current is not None and self._since_candidate is not None:
                if stamp > self._since_candidate:
                    self._anchor_to_current = self._anchor_to_current @ proposed
            if self._since_candidate is not None:
                endpoint, endpoint_info = self._rolling_endpoint(stamp)
                if endpoint is not None:
                    endpoint_beam = endpoint.get("same_beam_fit") or {}
                    endpoint_slow_motion = (
                        endpoint_beam.get("translation_m", float("inf")) >
                        cfg.max_confirmed_endpoint_translation_m or
                        endpoint_beam.get("rotation_deg", float("inf")) >
                        cfg.max_confirmed_endpoint_rotation_deg)
                    rolling_confirmed = bool(
                        quality_ok and endpoint.get("fit_good") and
                        endpoint.get("near_identity_fit") and
                        endpoint.get("proposal_rejected") and
                        endpoint_beam.get("good") and not endpoint_slow_motion)
                if rolling_confirmed:
                    state = State.STOP_CONFIRMED
                    reason = "rolling_near_identity_endpoint_rejects_cumulative_proposal"
                    self._latched = True
                elif state != State.STOP_CANDIDATE:
                    state = State.UNKNOWN
                    reason = ("rolling_endpoint_not_validated" if endpoint is not None
                              else "rolling_endpoint_no_admissible_anchor")

        result = self._result(state, stamp, reason, quality=quality, pair=pair,
                            endpoint=endpoint,
                            rolling_endpoint=endpoint_info,
                            gap_invalidated=gap_invalidated,
                            candidate_age_s=(None if self._since_candidate is None else
                                             float(stamp - self._since_candidate)),
                            confirmation_latency_s=(None if self._anchor is None else
                                                    float(stamp - self._anchor[0])),
                            latched=self._latched,
                            identical_scan_payload=False,
                            raw_valid_point_count=raw_valid_point_count)
        # Expose a replacement suggestion only while the conservative stop
        # candidate/rolling-confirmation gates are active. MOVING/UNKNOWN never request it.
        pair_beam = (pair.get("same_beam_fit") or {}) if pair else {}
        validated_local_increment = bool(
            pair and quality_ok and pair["fit_good"] and pair["near_identity_fit"] and
            pair_beam.get("good") and
            (state == State.STOP_CANDIDATE and pair["proposal_rejected"] or
             state == State.STOP_CONFIRMED and rolling_confirmed))
        result["replace_candidate_increment"] = validated_local_increment
        result["recommended_relative_transform"] = (
            pair["recommended_relative_transform"] if validated_local_increment else None)
        return result

    def _result(self, state: State, stamp: float, reason: str, **extra) -> Dict[str, object]:
        result: Dict[str, object] = {
            "state": state.value,
            "timestamp": float(stamp),
            "reason": reason,
            "shadow_only": True,
            "trajectory_modified": False,
            "atlas_modified": False,
            "recommended_relative_transform": None,
            "replace_candidate_increment": False,
        }
        pair = extra.get("pair")
        if pair:
            result["recommended_relative_transform"] = pair["recommended_relative_transform"]
            result["replace_candidate_increment"] = pair["replace_candidate_increment"]
        result.update(extra)
        self._last_result = result
        return result
