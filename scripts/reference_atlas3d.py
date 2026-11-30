"""Immutable Route1 full-3D keyframe atlas and bounded local-submap loader.

The builder stores metadata only; original PRISM NPZ files remain authoritative.
The loader transforms raw LiDAR XYZ into the corrected world frame and applies
the shared BASE/range/voxel contract on demand.
"""
from __future__ import annotations

from collections import OrderedDict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


SCHEMA = "prism-reference-atlas3d/v1"
DEFAULT_K = 5
DEFAULT_RADIUS_M = 40.0
MIN_RANGE_M = 5.0
MAX_RANGE_M = 50.0
BASE_Z_MIN_M = -3.0
BASE_Z_MAX_M = 20.0
VOXEL_M = 0.25


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _read_tum(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) == 8 and not fields[0].startswith("#"):
            rows.append([float(x) for x in fields])
    if len(rows) < 2:
        raise ValueError(f"Route1 TUM trajectory has fewer than two rows: {path}")
    a = np.asarray(rows, dtype=np.float64)
    if not np.all(np.diff(a[:, 0]) > 0):
        raise ValueError("Route1 TUM timestamps must be strictly increasing")
    return a[:, 0], a[:, 1:4], a[:, 4:8]


def _interpolate_tum(track, stamp: float) -> tuple[np.ndarray, dict[str, Any]]:
    ts, xyz, quat = track
    i = int(np.searchsorted(ts, stamp, side="left"))
    if i < len(ts) and float(ts[i]) == float(stamp):
        # A creation can land exactly on a saved GT sample, including the first
        # or last row. Preserve that source pose directly; requiring a bracket
        # here would incorrectly reject valid boundary samples, while a tiny
        # synthetic interval would amount to extrapolation.
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = Rotation.from_quat(quat[i]).as_matrix()
        pose[:3, 3] = xyz[i]
        return pose, {"bracket_s": [float(ts[i]), float(ts[i])], "gap_s": 0.0,
                      "fraction": 0.0, "bracket_translation_m": 0.0,
                      "exact_sample": True}
    if i <= 0 or i >= len(ts):
        raise ValueError(f"Route1 GT does not bracket creation timestamp {stamp:.9f}")
    lo, hi = i - 1, i
    gap = float(ts[hi] - ts[lo])
    if gap <= 0.0 or gap > 2.0:
        raise ValueError(f"unsafe Route1 GT bracket gap {gap:.6f}s at {stamp:.9f}")
    alpha = float((stamp - ts[lo]) / gap)
    rot = Slerp(ts[[lo, hi]], Rotation.from_quat(quat[[lo, hi]]))([stamp])[0]
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rot.as_matrix()
    pose[:3, 3] = xyz[lo] * (1.0 - alpha) + xyz[hi] * alpha
    displacement = float(np.linalg.norm(xyz[hi] - xyz[lo]))
    return pose, {"bracket_s": [float(ts[lo]), float(ts[hi])], "gap_s": gap,
                  "fraction": alpha, "bracket_translation_m": displacement,
                  "exact_sample": False}


def _components(graph: dict) -> tuple[dict[int, int], dict[int, int]]:
    n = len(graph["vertices"])
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, adjacency in enumerate(graph["edges"]):
        for edge in adjacency:
            j = int(edge[0])
            if not 0 <= j < n:
                raise ValueError(f"graph edge index {j} is outside [0,{n})")
            a, b = find(i), find(j)
            if a != b:
                parent[b] = a
    roots = [find(i) for i in range(n)]
    sizes = {r: roots.count(r) for r in set(roots)}
    largest_root = min(sizes, key=lambda r: (-sizes[r], r))
    root_to_component = {r: i for i, r in enumerate(sorted(sizes, key=lambda r: (-sizes[r], r)))}
    return ({i: root_to_component[roots[i]] for i in range(n)},
            {root_to_component[r]: size for r, size in sizes.items()})


def build_reference_atlas(*, map_root: Path, route1_gt: Path, creation_matches: Path,
                          output_dir: Path) -> dict:
    """Build complete Route1 metadata from an immutable map and exact cloud matches."""
    map_root, route1_gt, creation_matches, output_dir = map(Path, (map_root, route1_gt, creation_matches, output_dir))
    graph_path = map_root / "map/graph.json"
    contract_path = map_root / "map/world_frame_contract.json"
    cloud_dir = map_root / "prism_logs/clouds"
    graph = json.loads(graph_path.read_text())
    contract = json.loads(contract_path.read_text())
    matches = json.loads(creation_matches.read_text())
    if matches.get("status") != "COMPLETE" or matches.get("matched_vertices") != len(graph["vertices"]):
        raise ValueError("creation-match inventory is incomplete; refusing approximate or invented poses")
    rows = {int(row["vertex_id"]): row for row in matches["rows"]}
    n = len(graph["vertices"])
    if set(rows) != set(range(n)):
        raise ValueError(f"creation-match rows do not cover map vertices 0..{n-1}")
    h = np.asarray(contract["transform_matrix_H"], dtype=np.float64)
    B_T_L = np.asarray(contract["grid_from_sensor"], dtype=np.float64)
    if h.shape != (4, 4) or B_T_L.shape != (4, 4):
        raise ValueError("map world-frame contract matrices must be 4x4")
    track = _read_tum(route1_gt)
    component_ids, component_sizes = _components(graph)
    largest_component = min(component_sizes, key=lambda c: (-component_sizes[c], c))
    graph_sha = _sha256(graph_path)
    contract_sha = _sha256(contract_path)
    report_rows = []
    probe_path = None
    source_inputs = {str(p): _sha256(p) for p in (graph_path, contract_path, route1_gt, creation_matches)}
    for v in range(n):
        src = rows[v]
        cloud_path = cloud_dir / src["cloud_file"]
        if _sha256(cloud_path) != src["cloud_npz_sha256"]:
            raise ValueError(f"raw map NPZ changed since matching for vertex {v}")
        if src.get("message_xyz_sha256") != src.get("xyz_sha256"):
            raise ValueError(f"raw bag XYZ hash differs from saved cloud for vertex {v}")
        if src.get("frame_id") != contract.get("sensor_frame_id"):
            raise ValueError(f"unexpected sensor frame for vertex {v}: {src.get('frame_id')!r}")
        if src.get("xyz_shape") != [65536, 3] or src.get("xyz_dtype") != "float32":
            raise ValueError(f"unexpected raw XYZ schema for vertex {v}: {src.get('xyz_shape')}, {src.get('xyz_dtype')}")
        if src.get("timestamp_provenance") not in {
            "verified37_exact_raw_xyz_match", "exact_route1_raw_xyz_sha256_match"
        }:
            raise ValueError(f"unsupported timestamp provenance for vertex {v}")
        if src.get("bag_path", "").find("route1_final") < 0:
            raise ValueError(f"non-Route1 source bag for vertex {v}: {src.get('bag_path')}")
        stamp = float(src["header_stamp_s"])
        T_route1_W_L, bracket = _interpolate_tum(track, stamp)
        T_W_L = h @ T_route1_W_L
        T_W_B = T_W_L @ np.linalg.inv(B_T_L)
        graph_pose = [float(x) for x in graph["vertices"][v]["pose_for_visualization"]]
        derived_graph_pose = [float(T_W_B[0, 3]), float(T_W_B[1, 3]),
                              float(np.arctan2(T_W_B[1, 0], T_W_B[0, 0]))]
        delta = [derived_graph_pose[0] - graph_pose[0], derived_graph_pose[1] - graph_pose[1],
                 _wrap_angle(derived_graph_pose[2] - graph_pose[2])]
        comp = component_ids[v]
        # Known Route1 tail discontinuities create implausible GT brackets; keep
        # their metadata but never inject that geometry into the default atlas.
        pose_valid = bracket["bracket_translation_m"] <= 20.0
        report_rows.append({
            "vertex_id": v,
            "component_id": comp,
            "component_size": component_sizes[comp],
            "in_largest_component": comp == largest_component,
            "pose_valid": bool(pose_valid),
            "mapping_valid": bool(pose_valid and comp == largest_component),
            "mapping_valid_reason": "largest_component_and_gt_bracket_ok" if pose_valid and comp == largest_component else
                ("source_gt_bracket_jump" if not pose_valid else "isolated_graph_component"),
            "cloud_file": src["cloud_file"],
            "cloud_npz_sha256": src["cloud_npz_sha256"],
            "xyz_sha256": src["xyz_sha256"],
            "xyz_shape": src["xyz_shape"],
            "xyz_dtype": src["xyz_dtype"],
            "stamp_s": stamp,
            "timestamp_provenance": src["timestamp_provenance"],
            "bag_path": src["bag_path"],
            "pointcloud_frame_id": src["frame_id"],
            "record_stamp_s": float(src["record_stamp_s"]),
            "record_minus_header_s": float(src["record_minus_header_s"]),
            "approximate_time_s": float(src["approximate_time_s"]),
            "approximate_time_source": src["approximate_time_source"],
            "approximate_minus_exact_s": float(src["approximate_time_s"]) - stamp,
            "route1_gt_interpolation": bracket,
            "T_W_L": T_W_L.tolist(),
            "T_W_B": T_W_B.tolist(),
            "graph_pose_xyyaw": graph_pose,
            "T_W_B_xyyaw": derived_graph_pose,
            "graph_minus_T_W_B_xyyaw": [-delta[0], -delta[1], -delta[2]],
            "graph_minus_T_W_B_xy_error_m": float(np.hypot(delta[0], delta[1])),
            "message_xyz_sha256": src["message_xyz_sha256"],
            "ros_serialized_sha256": src["ros_serialized_sha256"],
        })
    # Independently compare the exact37 subset and its full lidar poses.
    probes = [Path(name) for name in matches.get("source_inputs", {}) if name.endswith("target_creation_matches.json")]
    if not probes:
        raise ValueError("creation-match inventory lacks the verified37 reference")
    verified37 = json.loads(probes[0].read_text())
    for event in verified37["events"]:
        v = int(event["destination_vertex"])
        row = report_rows[v]
        if row["timestamp_provenance"] != "verified37_exact_raw_xyz_match":
            raise ValueError(f"verified37 provenance lost for vertex {v}")
        if abs(row["stamp_s"] - float(event["header_stamp_s"])) > 1e-9:
            raise ValueError(f"creation header stamp differs from verified37 for vertex {v}")
        delta_pose = np.max(np.abs(np.asarray(row["T_W_L"]) - np.asarray(event["T_W_L"])))
        if delta_pose > 1e-8:
            raise ValueError(f"full lidar pose differs from verified37 for vertex {v}: {delta_pose}")
        body_delta = np.max(np.abs(np.asarray(row["T_W_B_xyyaw"]) -
                                   np.asarray(event["route1_gt_body_pose_at_exact_cloud_stamp"])))
        if body_delta > 1e-8:
            raise ValueError(f"full body pose projection differs from verified37 for vertex {v}: {body_delta}")
        graph_delta = np.max(np.abs(np.asarray(row["graph_pose_xyyaw"]) -
                                    np.asarray(event["graph_final_vertex_pose"])))
        if graph_delta > 1e-8:
            raise ValueError(f"graph pose differs from verified37 for vertex {v}: {graph_delta}")
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema": SCHEMA,
        "route": "Route1",
        "status": "COMPLETE",
        "map_attempt": "full_attempt02",
        "qualification": "GT_MAPPING_SELF_REFERENTIAL",
        "map_source": str(map_root),
        "source_cloud_dir": str(cloud_dir),
        "world_frame_id": contract.get("output_frame_id", "route1_world_h_corrected"),
        "lidar_frame_id": contract.get("sensor_frame_id", "os_sensor_top"),
        "body_frame_id": contract.get("body_frame_id", "base_link"),
        "transform_semantics": "T_W_L = H * interpolated Route1 T_W_L; T_W_B = T_W_L * inverse(B_T_L); raw XYZ maps through T_W_L",
        "B_T_L": B_T_L.tolist(),
        "filter_contract": {"raw_range_m": [MIN_RANGE_M, MAX_RANGE_M], "base_z_m": [BASE_Z_MIN_M, BASE_Z_MAX_M],
                            "ground_points": "kept", "voxel_size_m": VOXEL_M},
        "default_query": {"k": DEFAULT_K, "max_distance_m": DEFAULT_RADIUS_M,
                          "component_policy": "largest_connected_component_only"},
        "component_sizes": {str(k): v for k, v in component_sizes.items()},
        "largest_component_id": largest_component,
        "vertex_count": n,
        "mapping_valid_vertex_count": sum(bool(r["mapping_valid"]) for r in report_rows),
        "timestamp_provenance_counts": {key: sum(r["timestamp_provenance"] == key for r in report_rows)
                                         for key in sorted({r["timestamp_provenance"] for r in report_rows})},
        "source_hashes": {"graph_json_sha256": graph_sha, "world_frame_contract_sha256": contract_sha,
                          "route1_gt_sha256": source_inputs[str(route1_gt)],
                          "creation_matches_sha256": source_inputs[str(creation_matches)]},
        "raw_cloud_hash_policy": "Each original NPZ hash and saved XYZ SHA256 is recorded per row; external source map is immutable; loader verifies NPZ on first use.",
        "rows": report_rows,
    }
    atlas_path = output_dir / "atlas.json"
    _atomic_json(atlas_path, metadata)
    _atomic_json(output_dir / "BUILD_REPORT.json", {
        "status": "COMPLETE", "atlas_json": str(atlas_path), "vertices": n,
        "valid_vertices": metadata["mapping_valid_vertex_count"],
        "components": metadata["component_sizes"], "timestamp_provenance_counts": metadata["timestamp_provenance_counts"],
        "max_graph_xy_error_m": max(r["graph_minus_T_W_B_xy_error_m"] for r in report_rows),
        "unmatched_rows": [], "source_clouds_copied": False,
        "note": "Full 3D pose coordinates come only from exact raw-cloud header timestamps; graph poses are planar diagnostics."})
    return metadata


class ReferenceAtlas:
    """Hash-checking lazy loader with bounded raw-cloud LRU and local submaps."""

    def __init__(self, metadata_path: Union[str, Path], cloud_dir: Optional[Union[str, Path]] = None,
                 max_cached_clouds: int = 8, include_all_components: bool = False):
        if max_cached_clouds < 1:
            raise ValueError("max_cached_clouds must be >= 1")
        self.metadata_path = Path(metadata_path)
        self.metadata = json.loads(self.metadata_path.read_text())
        if self.metadata.get("schema") != SCHEMA or self.metadata.get("route") != "Route1":
            raise ValueError("metadata is not a Route1 PRISM full-3D reference atlas")
        root = self.metadata_path.parent
        self.cloud_dir = Path(cloud_dir) if cloud_dir is not None else Path(self.metadata["source_cloud_dir"])
        self.max_cached_clouds = int(max_cached_clouds)
        self.include_all_components = bool(include_all_components)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._world_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._submap_cache: OrderedDict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.max_cached_submaps = 2
        self.last_query_vertex_ids: tuple[int, ...] = ()
        self._rows = {int(r["vertex_id"]): r for r in self.metadata["rows"]}
        if len(self._rows) != self.metadata["vertex_count"]:
            raise ValueError("atlas metadata vertex count mismatch")
        self._eligible = [r for r in self.metadata["rows"]
                          if (r["pose_valid"] if include_all_components else r["mapping_valid"])]
        if not self._eligible:
            raise ValueError("atlas has no eligible vertices")

    def _load_cloud(self, row: dict) -> np.ndarray:
        vid = int(row["vertex_id"])
        if vid in self._cache:
            self._cache.move_to_end(vid)
            return self._cache[vid]
        path = self.cloud_dir / row["cloud_file"]
        if _sha256(path) != row["cloud_npz_sha256"]:
            raise ValueError(f"raw cloud NPZ hash mismatch for vertex {vid}: {path}")
        with np.load(path) as z:
            xyz = np.ascontiguousarray(z["arr_0"])
        if list(xyz.shape) != row["xyz_shape"] or hashlib.sha256(xyz.tobytes()).hexdigest() != row["xyz_sha256"]:
            raise ValueError(f"raw XYZ content mismatch for vertex {vid}: {path}")
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"raw cloud {vid} must have shape Nx3")
        xyz = xyz.astype(np.float32, copy=False)
        self._cache[vid] = xyz
        self._cache.move_to_end(vid)
        while len(self._cache) > self.max_cached_clouds:
            self._cache.popitem(last=False)
        return xyz

    def _world_filtered(self, row: dict) -> np.ndarray:
        vid = int(row["vertex_id"])
        if vid in self._world_cache:
            self._world_cache.move_to_end(vid)
            return self._world_cache[vid]
        raw = self._load_cloud(row)
        range_m = np.linalg.norm(raw.astype(np.float64), axis=1)
        range_mask = (range_m >= MIN_RANGE_M) & (range_m <= MAX_RANGE_M)
        T_W_L = np.asarray(row["T_W_L"], dtype=np.float64)
        T_W_B = np.asarray(row["T_W_B"], dtype=np.float64)
        base_from_lidar = np.linalg.inv(T_W_B) @ T_W_L
        base_z = (raw @ base_from_lidar[:3, :3].T + base_from_lidar[:3, 3])[:, 2]
        keep = range_mask & (base_z >= BASE_Z_MIN_M) & (base_z <= BASE_Z_MAX_M)
        points = (raw[keep] @ T_W_L[:3, :3].T + T_W_L[:3, 3]).astype(np.float32)
        self._world_cache[vid] = points
        self._world_cache.move_to_end(vid)
        while len(self._world_cache) > self.max_cached_clouds:
            self._world_cache.popitem(last=False)
        return points

    def nearest_submap(self, query_xy, k: int = DEFAULT_K, max_distance_m: float = DEFAULT_RADIUS_M):
        """Return `(world_xyz[N,3], source_vertex_ids[N])` for nearest local keyframes."""
        q = np.asarray(query_xy, dtype=np.float64)
        if q.shape != (2,) or not np.all(np.isfinite(q)):
            raise ValueError("query_xy must be a finite [x,y] pair")
        if k < 1 or max_distance_m < 0:
            raise ValueError("k must be positive and max_distance_m nonnegative")
        candidates = []
        for row in self._eligible:
            t = np.asarray(row["T_W_B"], dtype=np.float64)
            d = float(np.linalg.norm(t[:2, 3] - q))
            if d <= max_distance_m:
                candidates.append((d, int(row["vertex_id"]), row))
        candidates.sort(key=lambda item: (item[0], item[1]))
        selected = candidates[:k]
        if not selected:
            self.last_query_vertex_ids = ()
            return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.int32)
        selected.sort(key=lambda item: item[1])
        cache_key = tuple(vid for _, vid, _ in selected)
        self.last_query_vertex_ids = cache_key
        if cache_key in self._submap_cache:
            self._submap_cache.move_to_end(cache_key)
            points, ids = self._submap_cache[cache_key]
            return points.copy(), ids.copy()
        all_world, all_ids = [], []
        for _, vid, row in selected:
            pts = self._world_filtered(row)
            if not len(pts):
                continue
            all_world.append(pts)
            all_ids.append(np.full(len(pts), vid, dtype=np.int32))
        if not all_world:
            return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.int32)
        points = np.concatenate(all_world, axis=0)
        ids = np.concatenate(all_ids)
        vox = np.floor(points / VOXEL_M).astype(np.int64)
        unique, inverse = np.unique(vox, axis=0, return_inverse=True)
        sums = np.zeros((len(unique), 3), dtype=np.float64)
        counts = np.bincount(inverse, minlength=len(unique)).astype(np.float64)
        np.add.at(sums, inverse, points)
        centroids = (sums / counts[:, None]).astype(np.float32)
        # A centroid can combine keyframes; give it the most frequent source ID,
        # with lowest ID as deterministic tie-break.
        pair_counts, pair_sizes = np.unique(np.column_stack((inverse, ids)), axis=0, return_counts=True)
        order = np.lexsort((pair_counts[:, 1], -pair_sizes, pair_counts[:, 0]))
        ordered = pair_counts[order]
        first = np.r_[True, ordered[1:, 0] != ordered[:-1, 0]]
        labels = np.empty(len(unique), dtype=np.int32)
        labels[ordered[first, 0]] = ordered[first, 1]
        self._submap_cache[cache_key] = (centroids, labels)
        self._submap_cache.move_to_end(cache_key)
        while len(self._submap_cache) > self.max_cached_submaps:
            self._submap_cache.popitem(last=False)
        return centroids.copy(), labels.copy()


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--map-root", type=Path, required=True)
    ap.add_argument("--route1-gt", type=Path, required=True)
    ap.add_argument("--creation-matches", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    metadata = build_reference_atlas(map_root=args.map_root, route1_gt=args.route1_gt,
                                     creation_matches=args.creation_matches, output_dir=args.output_dir)
    print(json.dumps({"status": metadata["status"], "vertices": metadata["vertex_count"],
                      "valid_vertices": metadata["mapping_valid_vertex_count"],
                      "output": str(args.output_dir / "atlas.json")}, indent=2))


if __name__ == "__main__":
    main()
