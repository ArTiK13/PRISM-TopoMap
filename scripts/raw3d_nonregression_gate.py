"""Opt-in, fail-closed raw 3D scan-to-reference non-regression guard.

Candidate-only module. It deliberately has no ROS dependency so its geometry
and failure behavior can be exercised in a CPU test process.
"""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


DEFAULTS = {"distance_cap_m": 2.0, "comparison_epsilon_m": 1e-9}


def _points3(a, allow_nonfinite=False):
    p = np.asarray(a, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] < 3 or not p.shape[0]:
        raise ValueError("empty_or_bad_cloud")
    p = p[:, :3]
    if not allow_nonfinite and not np.isfinite(p).all():
        raise ValueError("nonfinite_cloud")
    return p


def _prepare(points, b_t_l, filters):
    p = _points3(points, allow_nonfinite=True)
    t = np.asarray(b_t_l, dtype=np.float64)
    if t.shape != (4, 4) or not np.isfinite(t).all():
        raise ValueError("invalid_B_T_L")
    # Sensor range is measured in LiDAR coordinates. Apply B_T_L exactly once,
    # then the BASE-frame axis-aligned XY support and strict height masks.
    finite = np.isfinite(p).all(axis=1)
    sensor_range = np.linalg.norm(np.where(np.isfinite(p), p, 0.0), axis=1)
    p = p[finite & np.isfinite(sensor_range) &
          (sensor_range > 0.0) & (sensor_range >= filters["min_sensor_range_m"])]
    base = (t[:3, :3] @ p.T).T + t[:3, 3]
    base = base[(base[:, 0] > -filters["max_range_m"]) &
                (base[:, 0] < filters["max_range_m"]) &
                (base[:, 1] > -filters["max_range_m"]) &
                (base[:, 1] < filters["max_range_m"])]
    base = base[(base[:, 2] > filters["floor_height_m"]) &
                (base[:, 2] < filters["ceiling_height_m"])]
    if not len(base):
        raise ValueError("empty_after_filter")
    keys = np.floor(base / filters["voxel_size_m"]).astype(np.int64)
    unique, inv = np.unique(keys, axis=0, return_inverse=True)
    sums = np.zeros((len(unique), 3), dtype=np.float64)
    counts = np.bincount(inv)
    np.add.at(sums, inv, base)
    return sums / counts[:, None]


def _transform(points, pose):
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (3,) or not np.isfinite(pose).all():
        raise ValueError("invalid_pose")
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    out = np.asarray(points, dtype=np.float64).copy()
    out[:, 0] = c * points[:, 0] - s * points[:, 1] + x
    out[:, 1] = s * points[:, 0] + c * points[:, 1] + y
    return out


class Raw3DNonRegressionGate:
    """Scores corrected and predicted poses against one immutable scan/reference."""
    def __init__(self, config, expected_vertex_ids, logger=None):
        self.config = dict(config)
        self.logger = logger or (lambda event, **fields: None)
        self.enabled = bool(self.config.get("enabled", False))
        self._trees = OrderedDict()
        self._source_stamp = None
        self._source_fingerprint = None
        self._source = None
        if not self.enabled:
            return
        if not self.config.get("reference_cloud_dir"):
            raise ValueError("raw3d_guard.reference_cloud_dir is required when enabled")
        self._validate_contract()
        self.reference_dir = Path(self.config["reference_cloud_dir"])
        self.expected_vertex_ids = {int(v) for v in expected_vertex_ids}
        files = {p.stem: p for p in self.reference_dir.glob("*.npz")}
        if set(files) != {str(v) for v in self.expected_vertex_ids}:
            raise ValueError("reference_cloud_inventory_does_not_match_graph_vertices")
        self.b_t_l = np.asarray(self.config["grid_from_sensor"], dtype=np.float64)
        self.filters = {k: float(self.config[k]) for k in (
            "min_sensor_range_m", "max_range_m", "floor_height_m",
            "ceiling_height_m", "voxel_size_m")}
        self.distance_cap_m = DEFAULTS["distance_cap_m"]
        self.epsilon_m = DEFAULTS["comparison_epsilon_m"]
        if (not np.isfinite(list(self.filters.values())).all() or
                self.filters["min_sensor_range_m"] <= 0 or
                self.filters["max_range_m"] <= 0 or
                self.filters["voxel_size_m"] <= 0 or
                self.filters["ceiling_height_m"] <= self.filters["floor_height_m"] or
                not np.isfinite([self.distance_cap_m, self.epsilon_m]).all() or
                self.distance_cap_m <= 0 or self.epsilon_m < 0):
            raise ValueError("invalid_raw3d_filter_or_score_parameters")
        r = self.b_t_l[:3, :3]
        if (not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-6) or
                not np.isclose(np.linalg.det(r), 1.0, rtol=0, atol=1e-6) or
                not np.allclose(self.b_t_l[3], [0., 0., 0., 1.], rtol=0, atol=1e-8)):
            raise ValueError("grid_from_sensor_must_be_rigid_homogeneous_transform")
        # Startup verifies presence and schema only. Content scoring/tree
        # construction is lazy, bounded, and a bad target rejects that event.
        for vertex_id, p in files.items():
            try:
                with np.load(p, allow_pickle=False) as archive:
                    raw = archive["arr_0"]
                if raw.ndim != 2 or raw.shape[1] < 3 or raw.shape[0] == 0:
                    raise ValueError("empty_or_bad_cloud")
            except Exception as exc:
                raise ValueError("invalid_reference_cloud_{}: {}".format(vertex_id, exc))

    def _validate_contract(self):
        t = np.asarray(self.config.get("grid_from_sensor"), dtype=np.float64)
        if t.shape != (4, 4) or not np.isfinite(t).all():
            raise ValueError("invalid_grid_from_sensor")

    def _load_reference(self, vertex_id):
        key = str(int(vertex_id))
        if key in self._trees:
            tree, points = self._trees.pop(key)
            self._trees[key] = (tree, points)
            return tree, points
        path = self.reference_dir / (key + ".npz")
        with np.load(path, allow_pickle=False) as archive:
            raw = archive["arr_0"]
        points = _prepare(raw, self.b_t_l, self.filters)
        tree = cKDTree(points)
        self._trees[key] = (tree, points)
        while len(self._trees) > 32:
            self._trees.popitem(last=False)
        return tree, points

    def _prepare_source(self, stamp, points):
        raw = _points3(points, allow_nonfinite=True)
        fingerprint = hashlib.sha256(np.ascontiguousarray(raw).view(np.uint8)).hexdigest()
        if self._source_stamp == stamp:
            if fingerprint != self._source_fingerprint:
                raise ValueError("source_changed_without_stamp_change")
            return self._source
        self._source = _prepare(raw, self.b_t_l, self.filters)
        self._source_stamp, self._source_fingerprint = stamp, fingerprint
        return self._source

    @staticmethod
    def _score(source, pose, tree, cap_m):
        transformed = _transform(source, pose)
        distances = tree.query(transformed, k=1, workers=1)[0]
        if not np.isfinite(distances).all() or len(distances) == 0:
            raise ValueError("invalid_distance_result")
        return float(np.minimum(distances, cap_m).mean())

    def evaluate(self, *, current_stamp, source_points, reference_vertex_id,
                 predicted_pose_at_current_stamp, corrected_pose_at_current_stamp,
                 path):
        record = {"path": path, "stamp": current_stamp,
                  "reference_vertex": reference_vertex_id}
        try:
            if not self.enabled:
                return True
            try:
                stamp_value = float(current_stamp)
            except (TypeError, ValueError):
                raise ValueError("invalid_current_stamp")
            if not np.isfinite(stamp_value):
                raise ValueError("invalid_current_stamp")
            source = self._prepare_source(current_stamp, source_points)
            tree, target = self._load_reference(reference_vertex_id)
            pred = self._score(source, predicted_pose_at_current_stamp, tree,
                               self.distance_cap_m)
            corr = self._score(source, corrected_pose_at_current_stamp, tree,
                               self.distance_cap_m)
            accepted = corr <= pred + self.epsilon_m
            record.update(source_points=len(source), reference_points=len(target),
                          predicted_capped_mean_m=pred, corrected_capped_mean_m=corr,
                          accepted=accepted,
                          reason="nonregression" if accepted else "capped_mean_regression")
        except Exception as exc:
            accepted = False
            record.update(source_points=(len(self._source) if self._source is not None else 0),
                          reference_points=0, predicted_capped_mean_m=None,
                          corrected_capped_mean_m=None, accepted=False,
                          reason="fail_closed:" + str(exc))
        self.logger("raw3d_nonregression", **record)
        return accepted
