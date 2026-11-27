"""Authoritative pose, geometry, and edit-gate mathematics."""
from dataclasses import dataclass
import math
import numpy as np

ANCHORS = (133, 362, 6, 197)
MAX_CRANIAL_RMS = 0.035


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
    if abs(yaw) > 15 or abs(pitch) > 12 or abs(roll) > 10 or reference_separation(points) < 55:
        raise FaceError("Face pose or native inner-canthal sampling is outside the gate.")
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


def reference_separation(points):
    return float(np.linalg.norm(points[133] - points[362]))


def cranial_fit(before, after, d_ref, spread):
    p_mean = before.mean(axis=0)
    q_mean = after.mean(axis=0)
    p = (before - p_mean) / d_ref
    q = (after - q_mean) / d_ref
    cross = q.T @ p
    u, singular, vt = np.linalg.svd(cross)
    for spectrum in (singular, np.linalg.svd(p.T @ p, compute_uv=False),
                     np.linalg.svd(q.T @ q, compute_uv=False)):
        if spectrum[-1] < 1e-6 or spectrum[0] / spectrum[-1] > 400:
            raise FaceError("Cranial proxies are ill-conditioned.")
    if min(np.linalg.svd(p, compute_uv=False)[-1], np.linalg.svd(q, compute_uv=False)[-1]) < spread:
        raise FaceError("Cranial proxies lack spatial support.")
    sign = 1.0 if np.linalg.det(u @ vt) > 0 else -1.0
    rotation = u @ np.diag([1.0, sign]) @ vt
    scale = (singular[0] + sign * singular[1]) / np.sum(p * p)
    if np.linalg.det(rotation) <= 0 or not math.isfinite(scale) or not .25 <= scale <= 4:
        raise FaceError("Invalid cranial similarity.")
    return rotation, scale, q_mean - scale * (rotation @ p_mean)


def cranial_order(points, reference):
    axis = points[1] - points[0]
    bridge = points[3] - points[2]
    return float((axis[0] * bridge[1] - axis[1] * bridge[0]) / reference ** 2)


def shape_metrics(source, source_pose, target, target_pose, spread):
    source, target = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if (source.shape != (478, 2) or target.shape != (478, 2)
            or not np.isfinite(source).all() or not np.isfinite(target).all()
            or max(np.max(np.abs(source)), np.max(np.abs(target))) > 1_000_000
            or not all(math.isfinite(value) for value in (source_pose.yaw, target_pose.yaw, source_pose.pitch, target_pose.pitch))
            or not math.isfinite(spread) or spread <= 0):
        raise FaceError("Invalid geometry evidence.")
    if abs(source_pose.yaw - target_pose.yaw) > 5 or abs(source_pose.pitch - target_pose.pitch) > 5:
        raise FaceError("Candidate view diverges from the reference.")
    d_ref, d_target = reference_separation(source), reference_separation(target)
    if min(d_ref, d_target) < 1e-3:
        raise FaceError("Inner-canthal reference is degenerate.")
    before, after = source[list(ANCHORS)], target[list(ANCHORS)]
    source_order, target_order = cranial_order(before, d_ref), cranial_order(after, d_target)
    if source_order * target_order <= 0 or min(abs(source_order), abs(target_order)) < .015:
        raise FaceError("Cranial laterality is reversed or indeterminate.")
    cranial_fit(before, after, d_ref, spread)
    residuals = []
    for held_out in range(len(ANCHORS)):
        train = np.arange(len(ANCHORS)) != held_out
        rotation, scale, shift = cranial_fit(before[train], after[train], d_ref, spread)
        error = scale * (rotation @ before[held_out]) + shift - after[held_out]
        residuals.append(float(np.linalg.norm(error)) / d_ref)
    rms = math.hypot(*residuals) / math.sqrt(len(ANCHORS))
    worst = max(residuals)
    if not math.isfinite(rms) or not math.isfinite(worst):
        raise FaceError("Non-finite geometry residual.")
    return rms, worst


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
