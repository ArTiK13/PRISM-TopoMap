"""Diagnostic-only reference selection and history-preserving SE(2) rebase.

No matcher scores or timestamps are inputs: this helper cannot change them.
Poses use (x, y, yaw), with transforms composed as world_from_local.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Callable, Tuple

Pose2 = Tuple[float, float, float]


def _check_pose(pose: Pose2) -> Pose2:
    if len(pose) != 3 or not all(math.isfinite(float(v)) for v in pose):
        raise ValueError("pose must contain three finite values")
    return tuple(float(v) for v in pose)  # type: ignore[return-value]


def select_reference(
    *,
    candidate_ids: Iterable[int],
    validated_neighbor_ids: Iterable[int],
    current_component_ids: Iterable[int],
    current_pose_world: Pose2,
    current_reference_id: int | None,
    poses: Mapping[int, Pose2],
    degree: Mapping[int, int],
    max_distance_m: float = 5.0,
    min_improvement_m: float = 0.25,
) -> int | None:
    """Prefer a validated, connected neighbor; otherwise choose nearest viable
    candidate in the current component. Degree-zero orphans are always skipped.
    Stable ID tie-breaking makes selection deterministic.
    """
    if (not math.isfinite(max_distance_m) or max_distance_m <= 0 or
            not math.isfinite(min_improvement_m) or min_improvement_m < 0):
        raise ValueError("distance limits must be finite and valid")
    candidates = set(candidate_ids)
    component_ids = set(current_component_ids)
    viable = set()
    for i in candidates.intersection(component_ids):
        if i not in poses or degree.get(i, 0) <= 0:
            continue
        try:
            _check_pose(poses[i])
        except (TypeError, ValueError):
            continue
        viable.add(i)
    current = _check_pose(current_pose_world)
    def distance(i: int) -> float:
        return math.hypot(float(poses[i][0]) - current[0],
                          float(poses[i][1]) - current[1])

    current_distance = math.inf
    if (current_reference_id in component_ids and current_reference_id in poses and
            degree.get(current_reference_id, 0) > 0):
        try:
            _check_pose(poses[current_reference_id])
            current_distance = distance(current_reference_id)
        except (TypeError, ValueError):
            pass
    qualified = {i for i in viable if distance(i) <= max_distance_m and
                 current_distance - distance(i) >= min_improvement_m}
    neighbors = qualified.intersection(validated_neighbor_ids)
    pool = neighbors if neighbors else qualified
    if not pool:
        if current_reference_id in viable:
            return current_reference_id
        return None
    return min(pool, key=lambda i: (distance(i), i))


def connected_component(start_id: int, validated_edges: Iterable[tuple[int, int]]) -> set[int]:
    """Undirected component using only edges that passed the metric validator."""
    adjacency: dict[int, set[int]] = {}
    for a, b in validated_edges:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    if start_id not in adjacency:
        return {start_id}
    seen, todo = set(), [start_id]
    while todo:
        node = todo.pop()
        if node in seen:
            continue
        seen.add(node)
        todo.extend(adjacency.get(node, ()) - seen)
    return seen


def compose(a: Pose2, b: Pose2) -> Pose2:
    """Return T_a T_b for planar poses."""
    ax, ay, at = _check_pose(a)
    bx, by, bt = _check_pose(b)
    c, s = math.cos(at), math.sin(at)
    return (ax + c * bx - s * by, ay + s * bx + c * by,
            math.atan2(math.sin(at + bt), math.cos(at + bt)))


def inverse(pose: Pose2) -> Pose2:
    x, y, yaw = _check_pose(pose)
    c, s = math.cos(yaw), math.sin(yaw)
    return (-c * x - s * y, s * x - c * y, -yaw)


def rebase_pose(pose_old_reference: Pose2, world_from_old: Pose2,
                world_from_new: Pose2) -> Pose2:
    """Express a pose in the new reference while preserving its world pose."""
    return compose(compose(inverse(world_from_new), world_from_old),
                   pose_old_reference)


def rebase_history(history: Iterable[Pose2], world_from_old: Pose2,
                   world_from_new: Pose2) -> list[Pose2]:
    """Rebase every history sample with one fixed frame transform."""
    old = _check_pose(world_from_old)
    new = _check_pose(world_from_new)
    return [rebase_pose(p, old, new) for p in history]


def rebase_stamped_state(
    current_pose: Pose2,
    stamped_history: Iterable[tuple[float, float, float, float]],
    rel_pose_vcur_to_loc: Pose2 | None,
    world_from_old: Pose2,
    world_from_new: Pose2,
) -> tuple[Pose2, list[tuple[float, float, float, float]], Pose2 | None]:
    """Re-express current pose, every [stamp,x,y,yaw] row, and localization
    relation in a new reference. Timestamps and history cardinality are kept.
    """
    old, new = _check_pose(world_from_old), _check_pose(world_from_new)
    transformed = []
    for row in stamped_history:
        if len(row) != 4 or not math.isfinite(float(row[0])):
            raise ValueError("history rows must be [finite_stamp,x,y,yaw]")
        p = rebase_pose((row[1], row[2], row[3]), old, new)
        transformed.append((float(row[0]), *p))
    loc = (None if rel_pose_vcur_to_loc is None else
           rebase_pose(rel_pose_vcur_to_loc, old, new))
    return rebase_pose(current_pose, old, new), transformed, loc


def apply_reference_rebase(
    model: object,
    new_id: int,
    new_vertex: object,
    old_to_new: Pose2,
    *,
    apply_pose_shift,
    mode: str,
    enabled: bool,
    world_pose_for: Callable[[int, Pose2], Pose2],
    diagnostic: Callable[[dict], None],
) -> bool:
    """Candidate stateful operation for localization mode only.

    It changes frame bookkeeping while preserving world poses. It deliberately
    does not access GT or write match confidence/freshness state.
    """
    if mode != "localization" or not enabled:
        return False
    if (getattr(model, "last_vertex_id", None) is None or
            getattr(model, "rel_pose_of_vcur", None) is None):
        return False
    old_id = model.last_vertex_id
    frame_change = inverse(old_to_new)
    old_world = world_pose_for(old_id, model.rel_pose_of_vcur)
    current = tuple(apply_pose_shift(frame_change, *model.rel_pose_of_vcur))
    history = [(float(row[0]), *apply_pose_shift(frame_change, *row[1:]))
               for row in model.rel_poses_stamped]
    loc = (None if model.rel_pose_vcur_to_loc is None else
           tuple(apply_pose_shift(frame_change, *model.rel_pose_vcur_to_loc)))
    new_world = world_pose_for(new_id, current)
    model.last_vertex_id = new_id
    model.last_vertex = new_vertex
    model.rel_pose_of_vcur = list(current)
    model.rel_poses_stamped = [list(row) for row in history]
    model.rel_pose_vcur_to_loc = None if loc is None else list(loc)
    dx, dy = float(new_world[0]) - float(old_world[0]), float(new_world[1]) - float(old_world[1])
    dyaw = math.atan2(math.sin(float(new_world[2]) - float(old_world[2])),
                      math.cos(float(new_world[2]) - float(old_world[2])))
    diagnostic({"old_id": old_id, "new_id": new_id,
                "world_pose_delta": (dx, dy, dyaw)})
    return True
