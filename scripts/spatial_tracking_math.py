"""Pure SE(2) gates used by the opt-in spatial candidate tracker proposal."""

import math


def normalize(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def compose_pose(pose, rel_pose):
    """Compose T_AB and T_BC using PRISM's (x, y, yaw) pose convention."""
    x, y, theta = pose
    rx, ry, rtheta = rel_pose
    return [x + rx * math.cos(theta) - ry * math.sin(theta),
            y + rx * math.sin(theta) + ry * math.cos(theta),
            normalize(theta + rtheta)]


def relative_pose(pose, target):
    """Return target pose in pose coordinates (T_pose,target)."""
    x, y, theta = pose
    tx, ty, ttheta = target
    dx, dy = tx - x, ty - y
    return [dx * math.cos(theta) + dy * math.sin(theta),
            -dx * math.sin(theta) + dy * math.cos(theta),
            normalize(ttheta - theta)]


def inverse_pose(pose):
    x, y, theta = pose
    return [-x * math.cos(theta) - y * math.sin(theta),
            x * math.sin(theta) - y * math.cos(theta), -theta]


def rank_spatial_candidates(vertices, estimated_pose, active_vertex_id,
                            radius_m=25.0, top_k=3, hysteresis_m=2.0):
    """Return (vertex_id, T_vertex_robot, distance) for plausible map poses."""
    ax, ay, _ = vertices[active_vertex_id]['pose_for_visualization']
    active_distance = math.hypot(estimated_pose[0] - ax, estimated_pose[1] - ay)
    candidates = []
    for vertex_id, vertex in enumerate(vertices):
        if vertex_id == active_vertex_id:
            continue
        pose = vertex['pose_for_visualization']
        distance = math.hypot(estimated_pose[0] - pose[0], estimated_pose[1] - pose[1])
        if distance <= radius_m and distance + hysteresis_m < active_distance:
            candidates.append((vertex_id, relative_pose(pose, estimated_pose), distance))
    candidates.sort(key=lambda row: (row[2], row[0]))
    return candidates[:top_k]


def registration_decision(predicted_rel, correction, pred_iou, iou_for_robot_to_vertex,
                          min_iou=0.3, iou_regression_tolerance=0.02,
                          max_translation_m=2.0, max_yaw_rad=math.radians(5.0)):
    """Validate registration and return (corrected T_vertex_robot, IoU).

    Correction is left-composed in the candidate vertex frame, matching the
    existing current-vertex correction path. Translation is measured at the
    robot pose after composition, so yaw corrections include their lever arm.
    The IoU callback runs only after all transform inputs pass finite checks,
    and runs exactly once for this candidate.
    """
    try:
        values = list(predicted_rel) + list(correction) + [pred_iou]
        if not all(math.isfinite(float(value)) for value in values):
            return None
    except (TypeError, ValueError):
        return None
    corrected_rel = compose_pose(correction, predicted_rel)
    # Both values are T_vertex_robot. Their XY difference measures the
    # robot-origin displacement in the shared vertex frame, including the
    # lever arm created by a yaw correction about the vertex origin.
    dx = corrected_rel[0] - predicted_rel[0]
    dy = corrected_rel[1] - predicted_rel[1]
    translation = math.hypot(dx, dy)
    yaw = abs(normalize(corrected_rel[2] - predicted_rel[2]))
    if translation > max_translation_m or yaw > max_yaw_rad:
        return None
    try:
        corrected_iou = float(iou_for_robot_to_vertex(inverse_pose(corrected_rel)))
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(corrected_iou):
        return None
    if corrected_iou <= min_iou:
        return None
    if corrected_iou + iou_regression_tolerance < pred_iou:
        return None
    return corrected_rel, corrected_iou


def pose_innovation(predicted_global, candidate_global):
    dx = candidate_global[0] - predicted_global[0]
    dy = candidate_global[1] - predicted_global[1]
    return math.hypot(dx, dy), abs(normalize(candidate_global[2] - predicted_global[2]))


def bounded_global_transition(predicted_global, candidate_vertex_pose, corrected_rel,
                              max_translation_m=2.0,
                              max_yaw_rad=math.radians(5.0)):
    """Return the composed map pose only when a vertex switch stays bounded."""
    values = list(predicted_global) + list(candidate_vertex_pose) + list(corrected_rel)
    if not all(math.isfinite(float(value)) for value in values):
        return None
    candidate_global = compose_pose(candidate_vertex_pose, corrected_rel)
    translation, yaw = pose_innovation(predicted_global, candidate_global)
    if translation > max_translation_m or yaw > max_yaw_rad:
        return None
    return candidate_global
