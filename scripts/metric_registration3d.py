"""Opt-in SIWO-propagated full-SE(3) point-to-plane map tracker.

The tracker has no GT input.  It consumes raw LiDAR XYZ, SIWO's planar odometry
pose, and an immutable reference atlas whose points are already in map world.
"""
from collections import OrderedDict
import math
import os
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _skew(v):
    x, y, z = [float(a) for a in v]
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _wrap_angle(angle):
    return float(math.atan2(math.sin(float(angle)), math.cos(float(angle))))


def validate_pose(T, name='pose'):
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError('{} must be a finite 4x4 matrix'.format(name))
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError('{} has invalid homogeneous row'.format(name))
    R = T[:3, :3]
    if (not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or
            not np.isclose(np.linalg.det(R), 1.0, atol=1e-5)):
        raise ValueError('{} rotation is not in SO(3)'.format(name))
    return T.copy()


def transform_points(T, points):
    return np.asarray(points, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]


def planar_pose(x, y, yaw):
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[0, 3], T[1, 3] = float(x), float(y)
    return T


def propagate_map_pose(T_W_B, T_WO_B_prev, T_WO_B_cur):
    """Compose SIWO body motion on the right of the map-frame body pose."""
    return (validate_pose(T_W_B) @ np.linalg.inv(validate_pose(T_WO_B_prev)) @
            validate_pose(T_WO_B_cur))


def voxel_centroids(points, voxel_m=0.25):
    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float64)
    keys = np.floor(points / float(voxel_m)).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    sums = np.zeros((int(inverse.max()) + 1, 3), dtype=np.float64)
    counts = np.bincount(inverse)
    np.add.at(sums, inverse, points)
    return sums / counts[:, None]


def prepare_source(raw_xyz, T_B_L, voxel_m=0.25):
    """Range crop in raw LiDAR frame, transform once, then base-z crop."""
    raw = np.asarray(raw_xyz, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] < 3:
        raise ValueError('source cloud must be Nx3 or wider')
    raw = raw[:, :3]
    finite = np.isfinite(raw).all(axis=1)
    ranges = np.linalg.norm(np.where(np.isfinite(raw), raw, 0.0), axis=1)
    keep = finite & (ranges >= 5.0) & (ranges <= 50.0)
    base = transform_points(validate_pose(T_B_L, 'T_B_L'), raw[keep])
    keep_z = (base[:, 2] >= -3.0) & (base[:, 2] <= 20.0)
    down = voxel_centroids(base[keep_z], voxel_m)
    return down, {'raw': int(len(raw)), 'finite': int(finite.sum()),
                  'range': int(keep.sum()), 'base_z': int(keep_z.sum()),
                  'downsampled': int(len(down))}


def _se3_log(T):
    """SE(3) logarithm ordered [translation tangent, rotation tangent]."""
    T = validate_pose(T)
    w = Rotation.from_matrix(T[:3, :3]).as_rotvec()
    theta = float(np.linalg.norm(w))
    W = _skew(w)
    if theta < 1e-7:
        V_inv = np.eye(3) - 0.5 * W + (W @ W) / 12.0
    else:
        a = 1.0 / (theta * theta) - (1.0 + math.cos(theta)) / (2.0 * theta * math.sin(theta))
        V_inv = np.eye(3) - 0.5 * W + a * (W @ W)
    v = V_inv @ T[:3, 3]
    return np.concatenate([v, w])


def _exp_update(T, delta):
    delta = np.asarray(delta, dtype=np.float64)
    out = np.eye(4)
    out[:3, :3] = T[:3, :3] @ Rotation.from_rotvec(delta[3:]).as_matrix()
    out[:3, 3] = T[:3, 3] + T[:3, :3] @ delta[:3]
    return out


def estimate_target_normals(points, radius_m=1.5, k=20, min_neighbors=6,
                            curvature_max=0.1, mid_eigen_min=1e-6):
    """Batch local PCA normals; rejects line-like and non-planar support."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('target points must be Nx3')
    n = len(points)
    normals = np.full((n, 3), np.nan, dtype=np.float64)
    accepted = np.zeros(n, dtype=bool)
    reasons = {'too_few_neighbors': 0, 'nonplanar': 0, 'line_or_point': 0}
    if n == 0:
        return normals, accepted, dict(reasons, total=0, accepted=0)
    tree = cKDTree(points)
    distances, indices = tree.query(points, k=min(int(k), n),
                                    distance_upper_bound=float(radius_m), workers=1)
    if distances.ndim == 1:
        distances, indices = distances[:, None], indices[:, None]
    valid_neighbors = np.isfinite(distances) & (indices < n)
    counts = valid_neighbors.sum(axis=1)
    enough = counts >= int(min_neighbors)
    reasons['too_few_neighbors'] = int((~enough).sum())
    if enough.any():
        safe_indices = np.minimum(indices[enough], n - 1)
        mask = valid_neighbors[enough]
        neighbors = points[safe_indices]
        neighbor_counts = mask.sum(axis=1).astype(np.float64)
        means = (neighbors * mask[:, :, None]).sum(axis=1) / neighbor_counts[:, None]
        centered = (neighbors - means[:, None, :]) * mask[:, :, None]
        cov = np.einsum('nki,nkj->nij', centered, centered) / neighbor_counts[:, None, None]
        values, vectors = np.linalg.eigh(cov)
        values = np.maximum(values, 0.0)
        total = values.sum(axis=1)
        planar = (total > 1e-15) & (values[:, 0] / np.maximum(total, 1e-15) <= curvature_max)
        line = values[:, 1] <= mid_eigen_min
        reasons['nonplanar'] = int((~planar).sum())
        reasons['line_or_point'] = int((planar & line).sum())
        good = planar & ~line
        rows = np.flatnonzero(enough)
        normals[rows[good]] = vectors[good, :, 0]
        accepted[rows[good]] = True
    reasons.update({'total': int(n), 'accepted': int(accepted.sum())})
    return normals, accepted, reasons


def _huber_cost(residual, delta=0.3, sigma=0.15):
    """Unnormalized Huber data objective with the production IRLS scaling."""
    r = np.abs(np.asarray(residual, dtype=np.float64))
    rho = np.where(r <= delta, 0.5 * r * r,
                   delta * (r - 0.5 * delta))
    return float(np.sum(rho) / (sigma * sigma))

class MetricRegistration3D:
    """SIWO-propagated scan-to-atlas point-to-plane tracker."""

    def __init__(self, atlas, T_B_L, initial_T_W_B, logger=None,
                 trajectory_path=None, fit_period_s=0.5,
                 ground_split_enabled=False, stationary_guard_enabled=False):
        self.atlas = atlas
        self.T_B_L = validate_pose(T_B_L, 'T_B_L')
        self.seed_pose = validate_pose(initial_T_W_B, 'initial_T_W_B')
        self.pose = self.seed_pose.copy()
        self.previous_odom = None
        self.previous_pose = None
        self.last_fit_stamp = None
        self.fit_period_s = float(fit_period_s)
        if self.fit_period_s != 0.5:
            raise ValueError('metric_registration3d fit_period_s is fixed at 0.5 s')
        self.logger = logger
        self.ground_split_enabled = bool(ground_split_enabled)
        self.stationary_guard_enabled = bool(stationary_guard_enabled)
        self.stationary_guard = None
        if self.stationary_guard_enabled:
            # Keep the reviewed guard optional and lazily loaded so default
            # production behavior and imports remain unchanged.
            from lidar_stationary_guard import LidarStationaryGuard
            self.stationary_guard = LidarStationaryGuard()
        self.trajectory_path = trajectory_path
        self.normal_cache = OrderedDict()
        self.last_result = {'status': 'initialized', 'accepted': False}
        if trajectory_path:
            parent = os.path.dirname(trajectory_path)
            if parent and not os.path.isdir(parent):
                os.makedirs(parent)
            with open(trajectory_path, 'w'):
                pass

    def _log(self, event, **fields):
        if self.logger is not None:
            self.logger(event, **fields)

    def _write_pose(self, stamp):
        if not self.trajectory_path:
            return
        q = Rotation.from_matrix(self.pose[:3, :3]).as_quat()
        with open(self.trajectory_path, 'a') as stream:
            stream.write('{:.9f} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f}\n'.format(
                float(stamp), self.pose[0, 3], self.pose[1, 3], self.pose[2, 3],
                q[0], q[1], q[2], q[3]))

    def _target(self, pose):
        points, ids = self.atlas.nearest_submap(
            pose[:2, 3], k=5, max_distance_m=40.0)
        points = np.asarray(points, dtype=np.float64)
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) != len(ids):
            raise ValueError('ReferenceAtlas.nearest_submap returned invalid point/ID arrays')
        selected_ids = getattr(self.atlas, 'last_query_vertex_ids', ())
        key = tuple(sorted(set(int(i) for i in selected_ids)))
        if not key:
            # Small test atlases may expose only the unchanged public
            # (points, per-centroid IDs) return value.
            key = tuple(sorted(set(int(i) for i in ids)))
        cached = self.normal_cache.get(key)
        if cached is None:
            normals, valid, counts = estimate_target_normals(points)
            valid_ids = np.flatnonzero(valid)
            tree = cKDTree(points[valid_ids]) if len(valid_ids) else None
            cached = (points, ids, normals, valid, valid_ids, tree, counts)
            self.normal_cache[key] = cached
            while len(self.normal_cache) > 8:
                self.normal_cache.popitem(last=False)
        else:
            self.normal_cache.move_to_end(key)
            # The same vertex IDs must resolve to byte-identical world points.
            if (cached[0].shape != points.shape or
                    not np.array_equal(cached[0], points) or
                    not np.array_equal(cached[1], ids)):
                raise ValueError('atlas changed cloud data for cached vertex set')
        return cached

    @staticmethod
    def _lever_arm(source):
        if len(source) == 0:
            return 1.0
        return max(float(np.sqrt(np.mean(np.sum(source * source, axis=1)))), 1e-6)

    @staticmethod
    def _geometry(source, target, target_normals, valid_target, valid_ids, tree,
                 pose, lever):
        if len(source) == 0 or tree is None:
            return None
        world = transform_points(pose, source)
        distance, local = tree.query(world, k=1, distance_upper_bound=2.0, workers=1)
        good = np.isfinite(distance) & (local < len(valid_ids))
        source_ids = np.flatnonzero(good)
        if len(source_ids) == 0:
            return {'source_ids': source_ids, 'target_ids': np.empty(0, dtype=int),
                    'residual': np.empty(0), 'J': np.empty((0, 6)),
                    'distance': np.empty(0), 'missing': len(source)}
        target_ids = valid_ids[local[good]]
        residual = np.einsum('ij,ij->i', target_normals[target_ids],
                              world[source_ids] - target[target_ids])
        p = source[source_ids]
        n = target_normals[target_ids]
        R = pose[:3, :3]
        px = np.zeros((len(p), 3, 3), dtype=np.float64)
        px[:, 0, 1], px[:, 0, 2] = -p[:, 2], p[:, 1]
        px[:, 1, 0], px[:, 1, 2] = p[:, 2], -p[:, 0]
        px[:, 2, 0], px[:, 2, 1] = -p[:, 1], p[:, 0]
        Jt = n @ R
        Jr = -np.einsum('ni,nij->nj', n @ R, px) / lever
        return {'source_ids': source_ids, 'target_ids': target_ids,
                'residual': residual, 'J': np.concatenate([Jt, Jr], axis=1),
                'distance': distance[good], 'missing': int(len(source) - len(source_ids))}

    @staticmethod
    def _prior_residual_jacobian(pose, prediction, lever):
        rel = np.linalg.inv(pose) @ prediction
        residual = _se3_log(rel)
        J = np.zeros((6, 6), dtype=np.float64)
        eps = 1e-6
        for axis in range(6):
            d = np.zeros(6, dtype=np.float64)
            d[axis] = eps
            tangent = d.copy()
            if axis >= 3:
                tangent[axis] /= lever
            plus = _se3_log(np.linalg.inv(_exp_update(pose, tangent)) @ prediction)
            minus = _se3_log(np.linalg.inv(_exp_update(pose, -tangent)) @ prediction)
            J[:, axis] = (plus - minus) / (2.0 * eps)
        return residual, J

    @staticmethod
    def _prior_sigmas(lever):
        # Translation tangent is body-local; rotation tangent is radians.
        return np.array([0.5, 0.5, 1.0,
                         math.radians(3.0), math.radians(3.0), math.radians(1.0)])

    def _fit(self, source, prediction, target_bundle):
        target, target_vertex_ids, normals, valid, valid_ids, tree, normal_counts = target_bundle
        lever = self._lever_arm(source)
        source_count = len(source)
        minimum = max(100, int(math.ceil(0.10 * source_count)))
        pose = prediction.copy()
        strong_rank = 0
        last_info = None
        total_step_clipped = False
        small_steps = 0
        status = 'max_iterations'
        iterations = 0
        started = time.monotonic()
        for iteration in range(30):
            iterations = iteration + 1
            geom = self._geometry(source, target, normals, valid, valid_ids, tree, pose, lever)
            if geom is None or len(geom['source_ids']) < minimum:
                status = 'insufficient_correspondences'
                break
            residual = geom['residual']
            abs_r = np.abs(residual)
            weights = np.ones_like(abs_r)
            tail = abs_r > 0.3
            weights[tail] = 0.3 / abs_r[tail]
            J = geom['J']
            # The geometric residual is measured in meters with a fixed
            # sigma=0.15 m. Scaling its objective preserves the geometric
            # eigenvectors/rank while expressing its weight beside the prior.
            weights *= 1.0 / (0.15 * 0.15)
            Hgeo = J.T @ (weights[:, None] * J)
            ggeo = J.T @ (weights * residual)
            eig, vec = np.linalg.eigh(Hgeo)
            largest = max(float(eig[-1]), 0.0)
            strong = eig > largest * 1e-3 if largest > 0.0 else np.zeros(6, dtype=bool)
            Q = vec[:, strong]
            strong_rank = int(strong.sum())
            if strong_rank == 0:
                status = 'degenerate_geometry'
                break
            prior_r, prior_J = self._prior_residual_jacobian(pose, prediction, lever)
            prior_sigmas = self._prior_sigmas(lever)
            prior_weights = 1.0 / (prior_sigmas * prior_sigmas)
            Hprior = prior_J.T @ (prior_weights[:, None] * prior_J)
            gprior = prior_J.T @ (prior_weights * prior_r)
            H = Q.T @ (Hgeo + Hprior) @ Q
            g = Q.T @ (ggeo + gprior)
            damping = max(1e-9, 1e-6 * float(np.trace(H)) / max(strong_rank, 1))
            try:
                delta_norm = -np.linalg.solve(H + np.eye(strong_rank) * damping, g)
            except np.linalg.LinAlgError:
                status = 'singular_solve'
                break
            delta_norm = Q @ delta_norm
            delta = delta_norm.copy()
            # The solver's normalized coordinates are u_rot = L * theta.
            delta[3:] /= lever
            trans_norm = float(np.linalg.norm(delta[:3]))
            rot_norm = float(np.linalg.norm(delta[3:]))
            step_clipped = trans_norm > 0.5 or rot_norm > math.radians(2.0)
            if trans_norm > 0.5:
                delta[:3] *= 0.5 / trans_norm
            if rot_norm > math.radians(2.0):
                delta[3:] *= math.radians(2.0) / rot_norm
            total_step_clipped = total_step_clipped or step_clipped
            pose = _exp_update(pose, delta)
            last_info = {'eigenvalues_scaled': np.maximum(eig, 0.0).tolist(),
                         'rank': strong_rank,
                         'condition_number_observed_subspace': (
                             float(eig[strong][-1] / eig[strong][0]) if strong_rank else None),
                         'weak_eigenvectors': vec[:, ~strong].tolist(),
                         'lever_arm_rms_m': lever,
                         'undamped_geometry_only': True}
            if np.linalg.norm(delta[:3]) < 1e-4 and np.linalg.norm(delta[3:]) < 1e-4:
                small_steps += 1
            else:
                small_steps = 0
            if small_steps >= 2:
                status = 'converged'
                break
        final = self._geometry(source, target, normals, valid, valid_ids, tree, pose, lever)
        if final is None:
            final = {'source_ids': np.empty(0, dtype=int), 'target_ids': np.empty(0, dtype=int),
                     'residual': np.empty(0), 'distance': np.empty(0), 'missing': source_count}
        missing_fraction = float(final['missing']) / max(source_count, 1)
        correction = _se3_log(np.linalg.inv(prediction) @ pose)
        rel_rpy = Rotation.from_rotvec(correction[3:]).as_euler('xyz')
        xy_translation = float(np.linalg.norm(correction[:2]))
        yaw = abs(float(rel_rpy[2]))
        tilt = float(np.linalg.norm(rel_rpy[:2]))
        bound_hit = (xy_translation > 2.0 or yaw > math.radians(3.0) or
                     tilt > math.radians(5.0) or abs(float(correction[2])) > 2.0)
        if len(final['source_ids']) < minimum:
            status = 'insufficient_correspondences'
        elif missing_fraction > 0.6:
            status = 'too_many_missing_correspondences'
        elif bound_hit:
            status = 'correction_bound_hit'
        elif last_info is None:
            status = 'no_observable_geometry'
        accepted = status in ('converged', 'max_iterations')
        abs_final = np.abs(final['residual'])
        inlier_fraction = float(np.mean(abs_final <= 0.3)) if len(abs_final) else 0.0
        result = {
            'status': status, 'accepted': accepted, 'iterations': iterations,
            'fit_walltime_s': float(time.monotonic() - started),
            'source_count': int(source_count), 'target_count': int(len(target)),
            'target_vertex_ids': sorted(set(int(i) for i in target_vertex_ids)),
            'normal_counts': normal_counts,
            'correspondences': int(len(final['source_ids'])),
            'fixed_query_count': int(source_count),
            'missing_fraction': missing_fraction,
            'point_to_plane_abs_median_m': float(np.median(abs_final)) if len(abs_final) else None,
            'point_to_plane_abs_p90_m': float(np.quantile(abs_final, 0.9)) if len(abs_final) else None,
            'huber_inlier_fraction': inlier_fraction,
            'information': last_info,
            'weak_modes_not_updated': int(6 - strong_rank),
            'step_clipped_any': bool(total_step_clipped),
            'correction_bound_hit': bool(bound_hit),
            'xy_correction_m': xy_translation,
            'z_correction_m': float(correction[2]),
            'yaw_correction_deg': float(math.degrees(yaw)),
            'tilt_correction_deg': float(math.degrees(tilt)),
        }
        if accepted:
            self.pose = pose
        return result

    @staticmethod
    def _rpy(pose):
        return Rotation.from_matrix(pose[:3, :3]).as_euler('xyz')

    @staticmethod
    def _ground_source(source):
        """Select scan ground by local PCA normal and the fixed base/range contract."""
        ranges = np.linalg.norm(source, axis=1)
        eligible = ((ranges >= 5.0) & (ranges <= 30.0) &
                    (source[:, 2] >= -3.0) & (source[:, 2] <= 0.5))
        ids = np.flatnonzero(eligible)
        if len(ids) < 30:
            return ids, {'eligible': int(len(ids)), 'normal_valid': 0}
        normals, valid, _ = estimate_target_normals(source[ids], radius_m=1.5, k=20,
                                                      min_neighbors=6)
        keep = valid & (np.abs(normals[:, 2]) >= 0.9)
        return ids[keep], {'eligible': int(len(ids)), 'normal_valid': int(keep.sum())}

    def _ground_target(self, bundle):
        target, ids, normals, valid, valid_ids, _, _ = bundle
        keep = valid.copy() & (np.abs(normals[:, 2]) >= 0.9)
        rows = getattr(self.atlas, '_rows', None)
        if rows is None:
            return np.empty(0, dtype=int), 'missing_keyframe_poses'
        # Each centroid inherits a keyframe ID. Evaluate its height in that
        # keyframe's base frame to remove roofs and other elevated surfaces.
        local_z_ok = np.zeros(len(target), dtype=bool)
        for vid in np.unique(ids[keep]):
            row = rows.get(int(vid))
            if row is None or row.get('T_W_B') is None:
                continue
            T_W_B = np.asarray(row['T_W_B'], dtype=np.float64)
            if T_W_B.shape != (4, 4) or not np.isfinite(T_W_B).all():
                continue
            rows_mask = ids == vid
            local = transform_points(np.linalg.inv(T_W_B), target[rows_mask])
            local_z_ok[rows_mask] = (local[:, 2] >= -3.0) & (local[:, 2] <= 0.5)
        keep &= local_z_ok
        selected = np.flatnonzero(keep)
        return selected, ('ok' if len(selected) else 'no_ground_target_points')

    @staticmethod
    def _patch_support(points, yaw=None):
        # Points are already expressed in the source BASE frame.
        longitudinal = points[:, 0]
        lateral = points[:, 1]
        patches = np.unique(np.floor(np.column_stack([longitudinal, lateral])).astype(int), axis=0)
        extents = (float(np.ptp(longitudinal)), float(np.ptp(lateral))) if len(points) else (0., 0.)
        return int(len(patches)), extents

    @staticmethod
    def _fixed_ground_pose(prediction, z, roll, pitch):
        yaw = MetricRegistration3D._rpy(prediction)[2]
        out = prediction.copy()
        out[:3, :3] = Rotation.from_euler('xyz', [roll, pitch, yaw]).as_matrix()
        out[2, 3] = z
        return out

    def _ground_geometry(self, source, source_ids, target, target_normals,
                         target_ids, tree, pose):
        if tree is None or len(source_ids) == 0:
            return None
        p = source[source_ids]
        world = transform_points(pose, p)
        # Use a horizontal search, then constrain vertical ambiguity relative
        # to the current predicted surface height before choosing the nearest.
        dxy, local = tree.query(world[:, :2], k=min(16, len(target_ids)),
                                distance_upper_bound=2.0, workers=1)
        if dxy.ndim == 1:
            dxy, local = dxy[:, None], local[:, None]
        candidate_ok = (np.isfinite(dxy) & (local < len(target_ids)))
        safe_local = np.minimum(local, len(target_ids) - 1)
        candidate_ids = target_ids[safe_local]
        dz = np.abs(target[candidate_ids, 2] - world[:, None, 2])
        candidate_ok &= dz <= 3.0
        score = dxy + 0.25 * dz
        score[~candidate_ok] = np.inf
        choice = np.argmin(score, axis=1)
        rows = np.flatnonzero(np.isfinite(score[np.arange(len(score)), choice]))
        if len(rows) == 0:
            return {'source_ids': np.empty(0, dtype=int), 'target_ids': np.empty(0, dtype=int),
                    'residual': np.empty(0), 'missing': len(source_ids)}
        src_out = source_ids[rows]
        tgt_out = candidate_ids[rows, choice[rows]]
        residual = np.einsum('ij,ij->i', target_normals[tgt_out],
                             world[rows] - target[tgt_out])
        return {'source_ids': src_out, 'target_ids': tgt_out, 'residual': residual,
                'missing': int(len(source_ids) - len(src_out)),
                'distance': dxy[rows, choice[rows]]}

    @staticmethod
    def _ground_fixed_residual(source, source_ids, target, target_ids,
                               target_normals, pose):
        world = transform_points(pose, source[source_ids])
        return np.einsum('ij,ij->i', target_normals[target_ids],
                         world - target[target_ids])

    @staticmethod
    def _ground_huber_cost(residual, patch_weights, delta=0.15):
        """Patch-balanced Huber objective, normalized by sigma squared (sigma=delta)."""
        residual = np.asarray(residual, dtype=np.float64)
        patch_weights = np.asarray(patch_weights, dtype=np.float64)
        abs_r = np.abs(residual)
        rho = np.where(abs_r <= delta, 0.5 * residual ** 2,
                       delta * (abs_r - 0.5 * delta))
        return float(np.sum(patch_weights * rho) / (delta ** 2))

    @staticmethod
    def _ground_cost_nonincrease(initial_cost, candidate_cost,
                                 abs_tolerance=1e-9, rel_tolerance=1e-8):
        tolerance = abs_tolerance + rel_tolerance * abs(float(initial_cost))
        return float(candidate_cost) - float(initial_cost) <= tolerance, tolerance

    @staticmethod
    def _ground_patch_population_weights(source, source_ids):
        """Give each occupied 1m XY source patch unit total weight."""
        points = source[source_ids]
        patch_keys = np.floor(points[:, :2]).astype(np.int64)
        _, patch_index, patch_counts = np.unique(
            patch_keys, axis=0, return_inverse=True, return_counts=True)
        return 1.0 / patch_counts[patch_index]

    def _ground_jacobian(self, source, source_ids, target, target_ids,
                         target_normals, prediction, params, lever):
        """Finite-difference Jacobian on fixed correspondences for one linearization."""
        eps = np.array([1e-4, 1e-5, 1e-5])
        J = np.empty((len(source_ids), 3), dtype=np.float64)
        for axis in range(3):
            d = np.zeros(3); d[axis] = eps[axis]
            plus = self._fixed_ground_pose(prediction, *(params + d))
            minus = self._fixed_ground_pose(prediction, *(params - d))
            rp = self._ground_fixed_residual(source, source_ids, target, target_ids,
                                             target_normals, plus)
            rm = self._ground_fixed_residual(source, source_ids, target, target_ids,
                                             target_normals, minus)
            J[:, axis] = (rp - rm) / (2.0 * eps[axis] * (lever if axis else 1.0))
        return J

    def _fit_ground(self, source, prediction, bundle):
        started = time.monotonic()
        target, _, normals, valid, valid_ids, _, _ = bundle
        source_ids, source_diag = self._ground_source(source)
        target_ids, target_status = self._ground_target(bundle)
        result = {'ground_accepted': False, 'ground_status': target_status,
                  'ground_source': source_diag, 'ground_correspondences': 0,
                  'ground_xy_yaw_invariant': True,
                  'ground_z_bound_m': 2.0, 'ground_tilt_bound_deg': 5.0,
                  'ground_residual_median_bound_m': 0.2,
                  'ground_residual_p90_bound_m': 0.5}
        if target_status != 'ok' or len(source_ids) < 30:
            result['ground_status'] = ('insufficient_source_ground' if len(source_ids) < 30
                                       else target_status)
            return prediction.copy(), result
        target_ids = np.intersect1d(target_ids, valid_ids, assume_unique=False)
        result['ground_target_candidates'] = int(len(target_ids))
        if len(target_ids) < 30:
            result['ground_status'] = 'insufficient_target_ground'
            return prediction.copy(), result
        tree = cKDTree(target[target_ids, :2])
        roll0, pitch0, yaw0 = self._rpy(prediction)
        pose = self._fixed_ground_pose(prediction, prediction[2, 3], roll0, pitch0)
        initial = pose.copy()
        lever = max(float(np.sqrt(np.mean(np.sum(source[source_ids] ** 2, axis=1)))), 1.0)
        initial_geom = self._ground_geometry(source, source_ids, target, normals,
                                             target_ids, tree, initial)
        initial_median = (float(np.median(np.abs(initial_geom['residual'])))
                          if initial_geom is not None and len(initial_geom['residual']) else float('inf'))
        matched_source = (source[initial_geom['source_ids']] if initial_geom is not None
                          else np.empty((0, 3)))
        patches, extents = self._patch_support(matched_source)
        result.update({'ground_patch_count': patches, 'ground_extent_m': list(extents)})
        if patches < 30 or extents[0] < 8.0 or extents[1] < 3.0:
            result['ground_status'] = 'insufficient_ground_footprint'
            result['ground_fit_walltime_s'] = float(time.monotonic() - started)
            return prediction.copy(), result
        target_normals = np.full_like(target, np.nan)
        target_normals[valid_ids] = normals[valid_ids]
        # Keep the initial fit's correspondences and 1 m source-patch weights
        # fixed for the acceptance objective. Re-association must not change
        # which source samples contribute to this before/after comparison.
        common_source_ids = initial_geom['source_ids'].copy()
        common_target_ids = initial_geom['target_ids'].copy()
        common_patch_weights = self._ground_patch_population_weights(source, common_source_ids)
        common_initial_residual = self._ground_fixed_residual(
            source, common_source_ids, target, common_target_ids, target_normals, initial)
        common_initial_cost = self._ground_huber_cost(common_initial_residual,
                                                       common_patch_weights)
        last_h = None
        for iteration in range(15):
            geom = self._ground_geometry(source, source_ids, target, target_normals,
                                         target_ids, tree, pose)
            if geom is not None:
                result['ground_correspondences'] = int(len(geom['source_ids']))
            if geom is None or len(geom['source_ids']) < 30:
                break
            points = source[geom['source_ids']]
            patch_keys = np.floor(points[:, :2]).astype(np.int64)
            _, patch_index, patch_counts = np.unique(
                patch_keys, axis=0, return_inverse=True, return_counts=True)
            patches, extents = self._patch_support(points)
            if patches < 30 or extents[0] < 8.0 or extents[1] < 3.0:
                result['ground_status'] = 'insufficient_ground_footprint'
                result['ground_fit_walltime_s'] = float(time.monotonic() - started)
                return prediction.copy(), result
            residual = geom['residual']
            weights = (np.minimum(1.0, 0.15 / np.maximum(np.abs(residual), 1e-12)) /
                       (0.15 ** 2 * patch_counts[patch_index]))
            r, p, _ = self._rpy(pose)
            params = np.array([pose[2, 3], r, p])
            J = self._ground_jacobian(source, geom['source_ids'], target,
                                      geom['target_ids'], target_normals,
                                      prediction, params, lever)
            H = J.T @ (weights[:, None] * J)
            eig = np.linalg.eigvalsh(H)
            if eig[-1] <= 0 or eig[0] <= eig[-1] * 1e-3:
                result['ground_status'] = 'degenerate_ground_geometry'
                return prediction.copy(), result
            last_h = H
            delta = -np.linalg.solve(H + np.eye(3) * (1e-8 * np.trace(H)),
                                     J.T @ (weights * residual))
            delta[1:] /= lever
            delta[0] = float(np.clip(delta[0], -.5, .5))
            angle_step = float(np.linalg.norm(delta[1:]))
            if angle_step > math.radians(2.0):
                delta[1:] *= math.radians(2.0) / angle_step
            pose = self._fixed_ground_pose(prediction, *(params + delta),)
            if np.linalg.norm(delta) < 1e-4:
                break
        final = self._ground_geometry(source, source_ids, target, target_normals,
                                      target_ids, tree, pose)
        if final is None or len(final['source_ids']) < 30:
            result['ground_status'] = 'insufficient_ground_correspondences'
            return prediction.copy(), result
        if last_h is None:
            result['ground_status'] = 'unobservable_ground_geometry'
            return prediction.copy(), result
        abs_r = np.abs(final['residual'])
        dz = float(pose[2, 3] - initial[2, 3])
        dr, dp, _ = self._rpy(pose)
        tilt = float(np.linalg.norm([dr - roll0, dp - pitch0]))
        final_median = float(np.median(abs_r))
        common_candidate_residual = self._ground_fixed_residual(
            source, common_source_ids, target, common_target_ids, target_normals, pose)
        common_candidate_cost = self._ground_huber_cost(common_candidate_residual,
                                                         common_patch_weights)
        common_cost_delta = common_candidate_cost - common_initial_cost
        common_cost_nonincrease, common_cost_tolerance = self._ground_cost_nonincrease(
            common_initial_cost, common_candidate_cost)

        # Final-association costs are useful diagnostics, but cannot decide
        # acceptance because their correspondence population may have changed.
        final_patch_weights = self._ground_patch_population_weights(source, final['source_ids'])
        final_common_initial_residual = self._ground_fixed_residual(
            source, final['source_ids'], target, final['target_ids'], target_normals, initial)
        final_common_candidate_residual = self._ground_fixed_residual(
            source, final['source_ids'], target, final['target_ids'], target_normals, pose)
        final_common_initial_cost = self._ground_huber_cost(final_common_initial_residual,
                                                             final_patch_weights)
        final_common_candidate_cost = self._ground_huber_cost(final_common_candidate_residual,
                                                               final_patch_weights)
        objective_diagnostics = {
            'ground_common_initial_cost_before': common_initial_cost,
            'ground_common_initial_cost_after': common_candidate_cost,
            'ground_common_cost_delta': common_cost_delta,
            'ground_common_cost_tolerance': common_cost_tolerance,
            'ground_common_cost_nonincrease': bool(common_cost_nonincrease),
            'ground_final_common_initial_cost_before': final_common_initial_cost,
            'ground_final_common_initial_cost_after': final_common_candidate_cost,
            'ground_final_common_cost_delta': final_common_candidate_cost - final_common_initial_cost,
        }
        if (abs(dz) > 2.0 or tilt > math.radians(5.0) or
                float(np.median(abs_r)) > 0.2 or float(np.quantile(abs_r, .9)) > 0.5 or
                not common_cost_nonincrease):
            result.update({'ground_status': 'ground_guard_rejected',
                           'ground_correspondences': int(len(final['source_ids'])),
                           'ground_z_correction_m': dz,
                           'ground_tilt_correction_deg': float(math.degrees(tilt)),
                           'ground_abs_median_m': float(np.median(abs_r)),
                           'ground_abs_p90_m': float(np.quantile(abs_r, .9)),
                           'ground_initial_abs_median_m': initial_median,
                           **objective_diagnostics})
            return prediction.copy(), result
        final_patches, final_extents = self._patch_support(source[final['source_ids']])
        if final_patches < 30 or final_extents[0] < 8.0 or final_extents[1] < 3.0:
            result.update({'ground_status': 'insufficient_ground_footprint',
                           'ground_correspondences': int(len(final['source_ids'])),
                           'ground_fit_walltime_s': float(time.monotonic() - started)})
            return prediction.copy(), result
        result.update({'ground_accepted': True, 'ground_status': 'accepted',
                       'ground_iterations': iteration + 1,
                       'ground_correspondences': int(len(final['source_ids'])),
                       'ground_patch_count': final_patches,
                       'ground_extent_m': list(final_extents),
                       'ground_abs_median_m': float(np.median(abs_r)),
                       'ground_initial_abs_median_m': initial_median,
                       'ground_abs_p90_m': float(np.quantile(abs_r, .9)),
                       'ground_z_correction_m': dz,
                       'ground_tilt_correction_deg': float(math.degrees(tilt)),
                       'ground_information_eigenvalues': np.linalg.eigvalsh(last_h).tolist(),
                       **objective_diagnostics,
                       'ground_fit_walltime_s': float(time.monotonic() - started)})
        return pose, result

    def _fixed_horizontal_residual(self, pose, source, target, normals,
                                   source_ids, target_ids):
        world = transform_points(pose, source[source_ids])
        return np.einsum('ij,ij->i', normals[target_ids],
                         world - target[target_ids])
    @staticmethod
    def _horizontal_prior_delta(pose, prediction, lever, yaw0):
        return np.array([pose[0, 3] - prediction[0, 3],
                         pose[1, 3] - prediction[1, 3],
                         lever * _wrap_angle(
                             MetricRegistration3D._rpy(pose)[2] - yaw0)])
    @staticmethod
    def _horizontal_cost(data_residual, pose, prediction, lever, yaw0):
        sigmas = np.array([0.5, 0.5, lever * math.radians(1.0)])
        prior_delta = MetricRegistration3D._horizontal_prior_delta(
            pose, prediction, lever, yaw0)
        data = _huber_cost(data_residual, delta=0.3, sigma=0.15)
        prior = float(0.5 * np.sum((prior_delta / sigmas) ** 2))
        return data, prior
    def _fit_horizontal(self, source, prediction, bundle):
        """Fit x/y/yaw by bounded GN steps accepted on fixed-pair Huber cost."""
        target, ids, normals, valid, valid_ids, _, normal_counts = bundle
        source_count = len(source)
        minimum = max(100, int(math.ceil(0.10 * source_count)))
        lever = self._lever_arm(source)
        valid_target = bundle[5]
        pose = prediction.copy()
        yaw0 = self._rpy(prediction)[2]
        information = None
        step_history = []
        accepted_steps = 0
        boundary_stall = False
        line_search_failed = False
        stationary = False
        iterations = 0
        initial_pair_ids = None

        def total_bounds(candidate):
            xy = float(np.linalg.norm(candidate[:2, 3] - prediction[:2, 3]))
            dyaw = abs(_wrap_angle(self._rpy(candidate)[2] - yaw0))
            return xy, dyaw

        def feasible_alpha(current, delta):
            """Largest alpha in [0,1] staying inside both total bounds."""
            def feasible(alpha):
                test = current.copy()
                test[0, 3] += alpha * delta[0]
                test[1, 3] += alpha * delta[1]
                roll, pitch, yaw = self._rpy(current)
                yaw += alpha * delta[2] / lever
                test[:3, :3] = Rotation.from_euler('xyz', [
                    self._rpy(prediction)[0], self._rpy(prediction)[1], yaw
                ]).as_matrix()
                xy, dyaw = total_bounds(test)
                return xy <= 2.0 + 1e-12 and dyaw <= math.radians(3.0) + 1e-12

            if feasible(1.0):
                return 1.0
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = (lo + hi) * 0.5
                if feasible(mid):
                    lo = mid
                else:
                    hi = mid
            return lo

        for iteration in range(15):
            iterations = iteration + 1
            geom = self._geometry(source, target, normals, valid, valid_ids,
                                  valid_target, pose, lever)
            if geom is None or len(geom['source_ids']) < minimum:
                break
            source_ids = np.asarray(geom['source_ids'], dtype=int)
            target_ids = np.asarray(geom['target_ids'], dtype=int)
            if initial_pair_ids is None:
                initial_pair_ids = (source_ids.copy(), target_ids.copy())
            target_n = normals[target_ids]
            world = transform_points(pose, source[source_ids])
            relative = world - pose[:3, 3]
            J = np.column_stack([
                target_n[:, 0], target_n[:, 1],
                (-target_n[:, 0] * relative[:, 1] +
                 target_n[:, 1] * relative[:, 0]) / lever
            ])
            residual = np.asarray(geom['residual'], dtype=np.float64)
            weights = np.minimum(1.0, 0.3 / np.maximum(np.abs(residual), 1e-12)) / (0.15 ** 2)
            Hdata = J.T @ (weights[:, None] * J)
            eig, vec = np.linalg.eigh(Hdata)
            strong = eig > eig[-1] * 1e-3 if eig[-1] > 0.0 else np.zeros(3, dtype=bool)
            rank = int(strong.sum())
            if rank == 0:
                break
            Q = vec[:, strong]
            sigmas = np.array([0.5, 0.5, lever * math.radians(1.0)])
            prior_delta = self._horizontal_prior_delta(pose, prediction, lever, yaw0)
            prior_w = 1.0 / (sigmas ** 2)
            Hprior = np.diag(prior_w)
            gradient = J.T @ (weights * residual) + prior_w * prior_delta
            reduced = Q.T @ (Hdata + Hprior) @ Q
            delta = Q @ -np.linalg.solve(reduced, Q.T @ gradient)

            xy_step = float(np.linalg.norm(delta[:2]))
            yaw_step = abs(float(delta[2] / lever))
            step_scale = min(1.0,
                             0.5 / xy_step if xy_step > 0.5 else 1.0,
                             math.radians(2.0) / yaw_step
                             if yaw_step > math.radians(2.0) else 1.0)
            delta *= step_scale
            step_yaw = float(delta[2] / lever)

            current_residual = self._fixed_horizontal_residual(
                pose, source, target, normals, source_ids, target_ids)
            data_before, prior_before = self._horizontal_cost(
                current_residual, pose, prediction, lever, yaw0)
            information = {
                'rank': rank,
                'weak_modes_not_updated': 3 - rank,
                'data_eigenvalues': eig.tolist(),
                'condition_number_observed_subspace': float(eig[-1] / eig[strong][0])
            }
            if np.linalg.norm(delta) < 1e-10:
                stationary = True
                step_history.append({
                    'iteration': iteration,
                    'correspondences': int(len(source_ids)),
                    'fixed_pair_cost_data_before': data_before,
                    'fixed_pair_cost_prior_before': prior_before,
                    'fixed_pair_cost_data_after': data_before,
                    'fixed_pair_cost_prior_after': prior_before,
                    'step_alpha': 0.0,
                    'feasible_alpha_limit': 1.0,
                    'xy_step_cap_scale': step_scale,
                    'proposed_step_xy_m': xy_step,
                    'proposed_step_yaw_deg': float(math.degrees(yaw_step)),
                    'total_xy_from_prediction_m': total_bounds(pose)[0],
                    'total_yaw_from_prediction_deg': float(math.degrees(total_bounds(pose)[1])),
                    'total_xy_bound_m': 2.0,
                    'total_yaw_bound_deg': 3.0,
                    'data_only_eigenvalues': eig.tolist(),
                    'rank': rank,
                    'accepted': False,
                    'stationary': True,
                    'boundary_limited': False
                })
                break
            alpha_limit = feasible_alpha(pose, np.array([
                delta[0], delta[1], delta[2]
            ]))
            bound_limited = alpha_limit < 1.0 - 1e-10
            accepted_alpha = 0.0
            data_after, prior_after = data_before, prior_before
            candidate = pose
            if alpha_limit > 1e-12:
                alpha = alpha_limit
                tolerance = 1e-12 * max(1.0, abs(data_before + prior_before))
                for _ in range(24):
                    trial = pose.copy()
                    trial[0, 3] += alpha * delta[0]
                    trial[1, 3] += alpha * delta[1]
                    roll0, pitch0, _ = self._rpy(prediction)
                    yaw = self._rpy(pose)[2] + alpha * step_yaw
                    trial[:3, :3] = Rotation.from_euler(
                        'xyz', [roll0, pitch0, yaw]).as_matrix()
                    trial_xy, trial_yaw = total_bounds(trial)
                    trial_residual = self._fixed_horizontal_residual(
                        trial, source, target, normals, source_ids, target_ids)
                    trial_data, trial_prior = self._horizontal_cost(
                        trial_residual, trial, prediction, lever, yaw0)
                    if (trial_xy <= 2.0 + 1e-10 and
                            trial_yaw <= math.radians(3.0) + 1e-10 and
                            trial_data + trial_prior <=
                            data_before + prior_before + tolerance):
                        candidate = trial
                        data_after, prior_after = trial_data, trial_prior
                        accepted_alpha = alpha
                        break
                    alpha *= 0.5
            if accepted_alpha > 0.0:
                pose = candidate
                accepted_steps += 1
            else:
                boundary_stall = bool(bound_limited or
                    total_bounds(pose)[0] >= 2.0 - 1e-8 or
                    total_bounds(pose)[1] >= math.radians(3.0) - 1e-8)
                line_search_failed = True

            step_history.append({
                'iteration': iteration,
                'correspondences': int(len(source_ids)),
                'fixed_pair_cost_data_before': data_before,
                'fixed_pair_cost_prior_before': prior_before,
                'fixed_pair_cost_data_after': data_after,
                'fixed_pair_cost_prior_after': prior_after,
                'step_alpha': accepted_alpha,
                'feasible_alpha_limit': alpha_limit,
                'xy_step_cap_scale': step_scale,
                'proposed_step_xy_m': xy_step,
                'proposed_step_yaw_deg': float(math.degrees(yaw_step)),
                'total_xy_from_prediction_m': total_bounds(pose)[0],
                'total_yaw_from_prediction_deg': float(math.degrees(total_bounds(pose)[1])),
                'total_xy_bound_m': 2.0,
                'total_yaw_bound_deg': 3.0,
                'data_only_eigenvalues': eig.tolist(),
                'rank': rank,
                'accepted': accepted_alpha > 0.0,
                'boundary_limited': bound_limited
            })
            if accepted_alpha == 0.0:
                break
            if np.linalg.norm(accepted_alpha * delta) < 1e-4:
                break

        final = self._geometry(source, target, normals, valid, valid_ids,
                               valid_target, pose, lever)
        if final is None:
            final = {'source_ids': np.empty(0, dtype=int),
                     'residual': np.empty(0), 'missing': source_count}
        missing = float(final['missing']) / max(source_count, 1)
        xy, yaw_delta = total_bounds(pose)
        initial_pair_cost = None
        if initial_pair_ids is not None:
            initial_source_ids, initial_target_ids = initial_pair_ids
            before_residual = self._fixed_horizontal_residual(
                prediction, source, target, normals,
                initial_source_ids, initial_target_ids)
            after_residual = self._fixed_horizontal_residual(
                pose, source, target, normals,
                initial_source_ids, initial_target_ids)
            before_data, before_prior = self._horizontal_cost(
                before_residual, prediction, prediction, lever, yaw0)
            after_data, after_prior = self._horizontal_cost(
                after_residual, pose, prediction, lever, yaw0)
            initial_pair_cost = {
                'pair_count': int(len(initial_source_ids)),
                'data_before': before_data,
                'prior_before': before_prior,
                'data_after': after_data,
                'prior_after': after_prior,
                'purpose': 'diagnostic only; not a final acceptance gate'
            }
        if len(final['source_ids']) < minimum:
            status = 'insufficient_correspondences'
        elif missing > 0.6:
            status = 'too_many_missing_correspondences'
        elif xy > 2.0 + 1e-9 or yaw_delta > math.radians(3.0) + 1e-9:
            status = 'correction_bound_hit'
        elif information is None:
            status = 'degenerate_horizontal_geometry'
        elif stationary:
            status = 'stationary'
        elif accepted_steps == 0:
            status = 'boundary_stall' if boundary_stall else 'line_search_failed'
        elif boundary_stall:
            status = 'boundary_stall'
        elif line_search_failed:
            status = 'line_search_stalled'
        elif iterations >= 15:
            status = 'max_iterations'
        else:
            status = 'accepted'

        accepted = status in ('accepted', 'max_iterations', 'boundary_stall',
                              'line_search_stalled', 'stationary') and accepted_steps > 0
        if accepted:
            self.pose = pose
        abs_residual = np.abs(final['residual'])
        return {
            'accepted': accepted,
            'status': status,
            'correspondences': int(len(final['source_ids'])),
            'missing_fraction': missing,
            'xy_correction_m': xy,
            'yaw_correction_deg': float(math.degrees(yaw_delta)),
            'point_to_plane_abs_median_m': float(np.median(abs_residual)) if len(abs_residual) else None,
            'point_to_plane_abs_p90_m': float(np.quantile(abs_residual, 0.9)) if len(abs_residual) else None,
            'information': information,
            'iterations': iterations,
            'accepted_steps': accepted_steps,
            'horizontal_boundary_stall': boundary_stall,
            'horizontal_line_search_failed': line_search_failed,
            'horizontal_fixed_pair_steps': step_history,
            'initial_fixed_pair_cost_diagnostic': initial_pair_cost,
            'source_count': source_count,
            'target_count': len(target),
            'target_vertex_ids': sorted(set(int(i) for i in ids)),
            'normal_counts': normal_counts
        }

    def _fit_ground_split(self, source, prediction, target_bundle):
        started = time.monotonic()
        ground_started = time.monotonic()
        ground_pose, ground = self._fit_ground(source, prediction, target_bundle)
        ground.setdefault('ground_fit_walltime_s', float(time.monotonic() - ground_started))
        horizontal_started = time.monotonic()
        horizontal = self._fit_horizontal(source, ground_pose, target_bundle)
        horizontal['horizontal_fit_walltime_s'] = float(time.monotonic() - horizontal_started)
        # The horizontal solver only commits on its own acceptance. Preserve
        # accepted ground corrections even when horizontal geometry rejects.
        if not horizontal['accepted']:
            self.pose = ground_pose.copy()
        roll0, pitch0, _ = self._rpy(ground_pose)
        roll1, pitch1, _ = self._rpy(self.pose)
        result = dict(horizontal)
        result.update(ground)
        result.update({'horizontal_status': horizontal['status'],
                       'horizontal_accepted': bool(horizontal['accepted']),
                       'accepted': bool(horizontal['accepted']),
                       'status': horizontal['status'],
                       'fit_walltime_s': float(time.monotonic() - started),
                       'ground_source_eligible': int(ground.get('ground_source', {}).get('eligible', 0)),
                       'ground_source_normal_valid': int(ground.get('ground_source', {}).get('normal_valid', 0)),
                       'ground_extent_longitudinal_m': float(ground.get('ground_extent_m', [0., 0.])[0]),
                       'ground_extent_lateral_m': float(ground.get('ground_extent_m', [0., 0.])[1]),
                       'ground_to_horizontal_tilt_invariant': bool(
                           abs(roll1 - roll0) < 1e-8 and abs(pitch1 - pitch0) < 1e-8),
                       'z_tilt_preserved_if_ground_rejected': not ground['ground_accepted']})
        return result

    def update(self, raw_xyz, odom_pose_xyyaw, stamp):
        """Propagate every scan; run scan-to-map registration at 2 Hz."""
        update_started = time.monotonic()
        stamp = float(stamp)
        raw_xyz = np.asarray(raw_xyz)
        raw_xyz_for_guard = raw_xyz[:, :3]
        # PRISM's SIWO topic is already expressed in the configured map frame.
        T_WO_B = planar_pose(*odom_pose_xyyaw)
        raw_delta_body = (np.eye(4, dtype=np.float64) if self.previous_odom is None
                          else np.linalg.inv(self.previous_odom) @ T_WO_B)
        guard_decision = None
        proposed_delta_lidar = None
        applied_delta_body = raw_delta_body
        replacement_applied = False
        if self.stationary_guard is not None:
            T_L_B = np.linalg.inv(self.T_B_L)
            proposed_delta_lidar = T_L_B @ raw_delta_body @ self.T_B_L
            guard_decision = self.stationary_guard.update(
                raw_xyz_for_guard, stamp, proposed_delta_lidar)
            replacement_applied = bool(
                self.previous_odom is not None and
                guard_decision.get('replace_candidate_increment', False))
            if replacement_applied:
                measured_delta_lidar = guard_decision.get('recommended_relative_transform')
                if measured_delta_lidar is None:
                    raise RuntimeError('stationary guard requested replacement without a measured transform')
                measured_delta_lidar = validate_pose(
                    measured_delta_lidar, 'stationary guard measured LiDAR increment')
                measured_delta_body = self.T_B_L @ measured_delta_lidar @ T_L_B
                yaw = Rotation.from_matrix(measured_delta_body[:3, :3]).as_euler('xyz')[2]
                applied_delta_body = planar_pose(
                    measured_delta_body[0, 3], measured_delta_body[1, 3], yaw)
        if self.previous_odom is None:
            seed_planar = planar_pose(
                self.seed_pose[0, 3], self.seed_pose[1, 3],
                Rotation.from_matrix(self.seed_pose[:3, :3]).as_euler('xyz')[2])
            self.pose = self.seed_pose @ np.linalg.inv(seed_planar) @ T_WO_B
            # Preserve the exact original first-callback seed. A guard may
            # inspect this scan with an identity proposal, but cannot replace it.
        else:
            if replacement_applied:
                self.pose = self.pose @ applied_delta_body
            else:
                self.pose = propagate_map_pose(self.pose, self.previous_odom, T_WO_B)
        # Always advance the raw odometry reference, including on replacement,
        # so later motion cannot accumulate a catch-up increment.
        self.previous_odom = T_WO_B
        source, counts = prepare_source(raw_xyz, self.T_B_L)
        should_fit = (self.last_fit_stamp is None or
                      stamp - self.last_fit_stamp >= self.fit_period_s - 1e-6)
        guard_fields = {}
        if guard_decision is not None:
            guard_fields = {
                'guard_state': guard_decision.get('state'),
                'guard_reason': guard_decision.get('reason'),
                'guard_quality_evidence': guard_decision,
                'raw_odom_increment_body': raw_delta_body.tolist(),
                'proposed_increment_lidar': proposed_delta_lidar.tolist(),
                'applied_increment_body': applied_delta_body.tolist(),
                'stationary_guard_replacement_applied': replacement_applied,
            }
        if replacement_applied:
            # A validated stationary replacement is not sent through the map
            # optimizer. Advance its cadence only when an ordinary fit was due.
            if should_fit:
                self.last_fit_stamp = stamp
            result = {'status': 'stationary_guard_increment', 'accepted': False,
                      'source_preprocessing': counts, 'fit_walltime_s': 0.0,
                      'map_fit_skipped': bool(should_fit), **guard_fields}
            self.last_result = result
            result['update_walltime_s'] = float(time.monotonic() - update_started)
            self._log('metric3d_rejected', **result)
            self._write_pose(stamp)
            return self.pose.copy(), result
        if not should_fit:
            self.last_result = {'status': 'propagated_between_fits', 'accepted': False,
                                'source_preprocessing': counts, 'fit_walltime_s': 0.0,
                                **guard_fields}
            self.last_result['update_walltime_s'] = float(time.monotonic() - update_started)
            self._write_pose(stamp)
            return self.pose.copy(), self.last_result
        self.last_fit_stamp = stamp
        prediction = self.pose.copy()
        try:
            target_bundle = self._target(prediction)
        except Exception as exc:
            result = {'status': 'atlas_error', 'accepted': False,
                      'reason': str(exc), 'source_preprocessing': counts,
                      'fit_walltime_s': 0.0}
            self.last_result = result
            result['update_walltime_s'] = float(time.monotonic() - update_started)
            self._log('metric3d_rejected', **result)
            self._write_pose(stamp)
            return self.pose.copy(), result
        target, ids = target_bundle[0], target_bundle[1]
        if len(target) == 0 or len(ids) == 0 or target_bundle[5] is None:
            result = {'status': 'insufficient_atlas_support', 'accepted': False,
                      'target_vertex_ids': sorted(set(int(i) for i in ids)),
                      'normal_counts': target_bundle[6], 'source_preprocessing': counts,
                      'fit_walltime_s': 0.0}
        elif len(source) < 100:
            result = {'status': 'insufficient_source_points', 'accepted': False,
                      'source_preprocessing': counts, 'target_vertex_ids': sorted(set(int(i) for i in ids)),
                      'fit_walltime_s': 0.0}
        else:
            result = (self._fit_ground_split(source, prediction, target_bundle)
                      if self.ground_split_enabled else
                      self._fit(source, prediction, target_bundle))
            result['source_preprocessing'] = counts
        self.last_result = result
        if guard_fields:
            result.update(guard_fields)
        result['update_walltime_s'] = float(time.monotonic() - update_started)
        self._log('metric3d_accepted' if result.get('accepted') else 'metric3d_rejected', **result)
        self._write_pose(stamp)
        return self.pose.copy(), result
