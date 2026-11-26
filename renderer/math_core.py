"""Authoritative pose, geometry, and edit-gate mathematics."""
from dataclasses import dataclass
import math
import numpy as np

ANCHORS = (33, 133, 362, 263, 168, 98, 327, 2)
RATIOS = ((133, 362), (98, 327), (168, 2), (33, 263), (33, 98), (263, 327))


class FaceError(ValueError):
    pass


@dataclass(frozen=True)
class Pose:
    pitch: float
    yaw: float
    roll: float
    ipd: float


def native_pose(matrix, points) -> Pose:
    matrix = np.asarray(matrix, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    if (matrix.shape != (4, 4) or points.shape != (478, 2) or not np.isfinite(matrix).all()
            or not np.isfinite(points).all() or matrix[2, 3] >= 0
            or np.max(np.abs(matrix[3] - [0, 0, 0, 1])) > 1e-5):
        raise FaceError("Invalid pose matrix or mesh.")
    linear = matrix[:3, :3]
    if np.linalg.det(linear) <= 0:
        raise FaceError("Reflected face transform.")
    u, singular, vt = np.linalg.svd(linear)
    if singular[-1] < 1e-6 or singular[0] / singular[-1] > 1.01:
        raise FaceError("Degenerate face transform.")
    rotation = u @ vt
    if abs(np.linalg.det(rotation) - 1) > 1e-5:
        raise FaceError("Invalid face axes.")
    pitch = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
    yaw = math.degrees(math.atan2(-rotation[2, 0], math.hypot(rotation[2, 1], rotation[2, 2])))
    roll = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
    ipd = float(np.linalg.norm(points[468] - points[473]))
    if abs(yaw) > 15 or abs(pitch) > 12 or abs(roll) > 10 or not math.isfinite(ipd) or ipd < 90:
        raise FaceError("Face pose or native pixel iris distance is outside the gate.")
    return Pose(pitch, yaw, roll, ipd)


def unit(vector):
    value = np.asarray(vector, dtype=np.float64)
    if value.shape != (512,) or not np.isfinite(value).all():
        raise FaceError("Invalid face embedding.")
    maximum = np.max(np.abs(value))
    if maximum <= 0:
        raise FaceError("Invalid face embedding.")
    scaled = value / maximum
    return (scaled / np.linalg.norm(scaled)).astype(np.float32)


def cosine(a, b):
    return float(np.clip(np.dot(unit(a), unit(b)), -1, 1))


def shape_metrics(source, source_pose, target, target_pose, spread):
    source, target = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    dimensions = (source_pose.ipd, target_pose.ipd, spread)
    if (source.shape != (478, 2) or target.shape != (478, 2)
            or not np.isfinite(source).all() or not np.isfinite(target).all()
            or max(np.max(np.abs(source)), np.max(np.abs(target))) > 1_000_000
            or min(source_pose.ipd, target_pose.ipd) < 90
            or not all(math.isfinite(value) for value in (source_pose.yaw, target_pose.yaw, source_pose.pitch, target_pose.pitch))
            or not all(math.isfinite(value) and value > 0 for value in dimensions)):
        raise FaceError("Invalid geometry evidence.")
    if abs(source_pose.yaw - target_pose.yaw) > 5 or abs(source_pose.pitch - target_pose.pitch) > 5:
        raise FaceError("Candidate view diverges from the reference.")
    before = source[list(ANCHORS)] / source_pose.ipd
    after = target[list(ANCHORS)] / target_pose.ipd
    before = before - before.mean(axis=0)
    after = after - after.mean(axis=0)
    if min(np.linalg.svd(before, compute_uv=False)[-1], np.linalg.svd(after, compute_uv=False)[-1]) < spread:
        raise FaceError("Face anchors lack spatial support.")
    u, values, vt = np.linalg.svd(after.T @ before)
    sign = 1.0 if np.linalg.det(u @ vt) > 0 else -1.0
    anchor_rotation = u @ np.diag([1., sign]) @ vt
    scale = (values[0] + sign * values[1]) / np.sum(after * after)
    if not math.isfinite(scale) or scale <= 0:
        raise FaceError("Invalid geometry scale.")
    rms = float(np.sqrt(np.mean(np.sum((before - scale * after @ anchor_rotation) ** 2, axis=1))))
    max_ratio = max(abs(float(np.linalg.norm(source[a] - source[b])) / source_pose.ipd
                        - float(np.linalg.norm(target[a] - target[b])) / target_pose.ipd) for a, b in RATIOS)
    if not math.isfinite(rms) or not math.isfinite(max_ratio):
        raise FaceError("Non-finite geometry residual.")
    return rms, max_ratio


def identity_allowed(score, lower, upper):
    return all(math.isfinite(x) for x in (score, lower, upper)) and -1 <= lower <= score <= upper <= 1


def edit_gate(before, after, targets, gates):
    """Return direction of a failed gate. Profile coefficients use estimator units."""
    material = False
    errors = set()
    for field, rule in gates.items():
        baseline, actual = before[field], after[field]
        target = targets[field]
        mde, drift, tolerance = rule["mde"], rule["drift"], rule["tolerance"]
        if (not all(math.isfinite(x) for x in (baseline, actual, target, mde, drift, tolerance))
                or mde <= 0 or min(drift, tolerance) < 0):
            return {"quality"}
        delta = target - baseline
        if abs(delta) < rule["mde"]:
            if abs(actual - baseline) > rule["drift"]:
                errors.add("over")
            continue
        material = True
        direction = 1 if delta > 0 else -1
        movement = direction * (actual - baseline)
        error = direction * (actual - target)
        if movement < rule["mde"] or error < -rule["tolerance"]:
            errors.add("under")
        elif error > rule["tolerance"]:
            errors.add("over")
    if not material:
        errors.add("no_edit")
    return errors
