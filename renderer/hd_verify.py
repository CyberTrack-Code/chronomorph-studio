"""Independent CPU verification and bounded linear-light detail transfer."""
from contextlib import ExitStack
import json

import cv2
import numpy as np

from .math_core import ANCHORS, MAX_CRANIAL_RMS, FaceError, cranial_fit, native_pose, reference_separation, shape_metrics
from .extrinsic_aging import CUTOFFS, lentigines_spots

FIVE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                 [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)
OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
        378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
REGIONS = ((116, 123, 147, 187, 205), (345, 352, 376, 411, 425), (33, 133, 159, 145),
           (263, 362, 386, 374), (61, 291, 0, 17), (172, 397, 152, 199), (10, 67, 297, 9))
SFACE_MINIMUM = .55
PREFERRED_COMPOSITE_RMS = .032


def transform(before, after, spread=.008):
    rotation, scale, shift = cranial_fit(before, after, np.linalg.norm(before[0] - before[1]), spread)
    return np.column_stack((scale * rotation, shift))


def aligned_crop(rgb, points):
    # Midpoints of the anatomical eye rims avoid using gaze as a crop transform.
    five = np.stack(((points[33] + points[133]) / 2, (points[263] + points[362]) / 2,
                     points[1], points[61], points[291]))
    if five[0, 0] >= five[1, 0] or five[3, 0] >= five[4, 0]:
        raise FaceError("The five-point reference is reversed.")
    # The cranial helper compares matched scales. Normalize the target eye span
    # during the fit so a high-resolution portrait can legitimately shrink to 112 px.
    ratio = np.linalg.norm(five[0] - five[1]) / np.linalg.norm(FIVE[0] - FIVE[1])
    affine = transform(five, FIVE * ratio) / ratio
    return cv2.warpAffine(rgb, affine, (112, 112), flags=cv2.INTER_LINEAR)


def landmarks(detector, rgb):
    import mediapipe as mp

    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if len(result.face_landmarks) != 1 or len(result.face_landmarks[0]) != 478:
        raise FaceError("One supported frontal face is required.")
    points = np.array([(p.x * rgb.shape[1], p.y * rgb.shape[0]) for p in result.face_landmarks[0]])
    try:
        return points, native_pose(result.facial_transformation_matrixes[0], points)
    except BaseException:
        points.fill(0)
        raise


def open_detector(path):
    import mediapipe as mp

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(path), delegate=mp.tasks.BaseOptions.Delegate.CPU),
        num_faces=2, output_facial_transformation_matrixes=True)
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def open_sface(path):
    import onnx
    import onnxruntime

    # The pinned local file is parsed without resolving any external tensor data.
    graph = onnx.load(path, load_external_data=False)
    if (graph.functions or graph.training_info or
            any(item.domain not in ("", "ai.onnx") for item in graph.opset_import) or
            any(node.domain not in ("", "ai.onnx") or any(attr.type in (4, 5, 9, 10, 11, 12)
                for attr in node.attribute) for node in graph.graph.node) or
            any(t.external_data or t.data_location for t in graph.graph.initializer) or
            graph.graph.sparse_initializer):
        raise FaceError("SFace contains an unsupported ONNX feature.")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    session = onnxruntime.InferenceSession(graph.SerializeToString(), sess_options=options,
                                           providers=["CPUExecutionProvider"])
    for nodes, name, shape in ((session.get_inputs(), "data", [1, 3, 112, 112]),
                               (session.get_outputs(), "fc1", [1, 128])):
        if len(nodes) != 1 or (nodes[0].name, nodes[0].shape, nodes[0].type) != (name, shape, "tensor(float)"):
            raise FaceError("SFace has an unexpected input or output contract.")
    return session


def descriptor(session, rgb, points):
    crop = aligned_crop(rgb, points)
    try:
        tensor = np.ascontiguousarray(crop.transpose(2, 0, 1)[None], dtype=np.float32)
    finally:
        crop.fill(0)
    try:
        raw, = session.run(["fc1"], {"data": tensor})
        try:
            vector = raw.astype(np.float64).reshape(-1)
        finally:
            raw.fill(0)
        norm = np.linalg.norm(vector)
        if vector.shape != (128,) or not np.isfinite(norm) or norm <= 1e-12:
            vector.fill(0)
            raise FaceError("Invalid SFace descriptor.")
        vector /= norm
        return vector
    finally:
        tensor.fill(0)


def srgb_to_linear(rgb):
    v = rgb.astype(np.float32) / 255
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def linear_to_srgb(linear):
    v = np.clip(linear, 0, 1)
    return np.rint(255 * np.where(v <= .0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - .055)).astype(np.uint8)


def gaussian(image, sigma):
    n = 2 * int(np.ceil(3 * sigma)) + 1
    return cv2.GaussianBlur(image, (n, n), sigma, borderType=cv2.BORDER_REFLECT)


def bandpass(image):
    return gaussian(image, .8) - gaussian(image, 2.4)


def detail_composite(target, generated, valid, protected_regions=()):
    t, g = srgb_to_linear(target), srgb_to_linear(generated)
    # Keep coarse contours protected and leave texture-scale changes eligible.
    # Canny on the unfiltered portrait also masks out the detail being measured.
    edges = cv2.Canny(gaussian(target, 1.4), 55, 110)
    for region in protected_regions:
        outline = cv2.convexHull(np.rint(region).astype(np.int32))
        cv2.fillConvexPoly(edges, outline, 255)
        cv2.polylines(edges, [outline], True, 255, thickness=13)
    protected = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) != 0
    supported = valid & ~protected
    factor = np.minimum(1, cv2.distanceTransform(supported.astype(np.uint8), cv2.DIST_L2, 5) / 6)
    factor = (factor * factor * (3 - 2 * factor))[..., None]
    detail = np.clip(bandpass(g) - bandpass(t), -np.minimum(.035, t), np.minimum(.035, 1 - t))
    output = linear_to_srgb(t + factor * detail)
    output[~supported] = target[~supported]
    return output, supported


def regional_checks(source, target, output, points, supported):
    baseline, goal, final = map(srgb_to_linear, (source, target, output))
    bands = tuple(bandpass(image) for image in (baseline, goal, final))
    low_drift = gaussian(final - goal, 3.2)
    energy = []
    for indices in REGIONS:
        polygon = cv2.convexHull(np.rint(points[list(indices)]).astype(np.int32))
        region = cv2.fillConvexPoly(np.zeros(target.shape[:2], np.uint8), polygon, 1).astype(bool)
        if np.count_nonzero(region) < 32:
            raise FaceError("A verification region lacks reliable support.")
        color_delta = np.mean((goal - baseline)[region], axis=0)
        measured_color = np.mean((final - baseline)[region], axis=0)
        material = [float(np.quantile(np.mean(frame[region], axis=1), .9)) for frame in (baseline, goal, final)]
        frequency = [float(np.mean(np.abs(frame[region]))) for frame in bands]
        if (np.max(np.abs(measured_color - color_delta)) > .008 or
                abs((material[2] - material[0]) - (material[1] - material[0])) > .015 or
                abs((frequency[2] - frequency[0]) - (frequency[1] - frequency[0])) > .012 or
                np.mean(np.abs(low_drift[region])) > .006):
            raise FaceError("The HD detail diverges from a regional Tier 1 edit.")
        energy.append(np.mean(np.abs((bands[2] - bands[1])[region])))
    contribution = float(max(energy))
    if not np.array_equal(output[~supported], target[~supported]):
        raise FaceError("HD verification found an off-region pixel change.")
    if contribution < .00035:
        raise FaceError(f"Local HD detail contribution {contribution:.6f} is below 0.000350.")
    return contribution

def geometry_drift(goal_points, goal_pose, candidate_points, candidate_pose, separation):
    rms, _ = shape_metrics(goal_points, goal_pose, candidate_points, candidate_pose, .008)
    return rms * reference_separation(goal_points) / separation


def require_identity(score):
    if not np.isfinite(score) or score < SFACE_MINIMUM:
        raise FaceError(f"SFace similarity {score:.6f} is below {SFACE_MINIMUM:.2f}.")


_LINEAR_CHANNELS = np.array([v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4
                             for v in np.arange(256, dtype=np.float64) / 255])
_EXTRINSIC_SPOTS = lentigines_spots()


def appearance_features(target, result, points, eligible, q, light):
    """Evaluate both images in the frozen target's aligned face coordinate system."""
    height, width = eligible.shape
    if (target.shape != (height, width, 3) or result.shape != target.shape or
            target.dtype != np.uint8 or result.dtype != np.uint8 or
            not np.isfinite(points).all() or not np.isfinite(light) or not np.isfinite(q).all()):
        raise FaceError("Extrinsic verification received invalid features.")
    left, right, forehead, chin = points[[234, 454, 10, 152]]
    cx, cy = (left[0] + right[0]) / 2, (forehead[1] + chin[1]) / 2
    rx = max(.06 * width, abs(right[0] - left[0]) * .54)
    ry = max(.06 * height, abs(chin[1] - forehead[1]) * .62)
    x = (np.arange(1, width - 1, dtype=np.float64) - cx) / rx
    abs_x = np.abs(x)
    nx = np.clip(.8 * x, -1, 1)
    totals = np.zeros((2, 6), dtype=np.float64)
    counts = np.zeros(6, dtype=np.int64)
    weights = np.array([.2126, .7152, .0722], dtype=np.float64)
    first = max(1, int(np.floor(cy - ry)))
    last = min(height - 1, int(np.ceil(cy + ry)))
    feature_active = (q[0], q[1], q[1], q[2], q[2], q[3])
    try:
        for row in range(first, last):
            y = (row - cy) / ry
            allowed = eligible[row - 1:row + 2].all(axis=0)
            guard = allowed[:-2] & allowed[1:-1] & allowed[2:]
            if not guard.any():
                continue
            forehead_support = (-.85 <= y <= -.32) & (abs_x <= .70)
            crease = forehead_support | ((-.42 <= y <= .04) & (abs_x >= .47) & (abs_x <= .87))
            pigment = forehead_support | ((-.25 <= y <= .38) & (abs_x >= .24) & (abs_x <= .83))
            spots = np.zeros_like(x)
            if q[1] and pigment.any():
                for sx, sy, sigma in _EXTRINSIC_SPOTS:
                    dy = (y - sy) / sigma
                    if abs(dy) < 3:
                        np.maximum(spots, np.exp(-((x - sx) / sigma) ** 2 - dy * dy), out=spots)
            malar = np.exp(-((abs_x - .52) / .22) ** 2 - ((y - .12) / .21) ** 2)
            ny = max(-1., min(1., .65 * y))
            nz = np.sqrt(np.maximum(0, 1 - nx * nx - ny * ny))
            length = np.sqrt(nx * nx + ny * ny + nz * nz)
            sheen = np.clip((nz + .18 * light * nx) / length, 0, 1) ** 6
            masks = (crease, pigment & (spots >= .30), pigment & (spots >= .035) & (spots < .18),
                     malar >= .48, (malar >= .12) & (malar < .32), sheen >= .55)
            masks = tuple((guard & mask) if active else None for active, mask in zip(feature_active, masks))
            counts += [np.count_nonzero(mask) if mask is not None else 0 for mask in masks]
            for index, image in enumerate((target, result)):
                # Three raster rows only. The aligned frames are already owned by verify_detail.
                linear = _LINEAR_CHANNELS[image[row - 1:row + 2]]
                luminance = linear @ weights
                center = luminance[1, 1:-1]
                columns = luminance.sum(axis=0)
                local = (columns[:-2] + columns[1:-1] + columns[2:]) / 9
                frequency = center - local
                redness = linear[1, 1:-1, 0] - .5 * (linear[1, 1:-1, 1] + linear[1, 1:-1, 2])
                values = (np.abs(frequency), center, center, redness, redness, np.maximum(0, frequency))
                for metric, (field, mask) in enumerate(zip(values, masks)):
                    if mask is not None:
                        totals[index, metric] += field[mask].sum(dtype=np.float64)
                for buffer in (linear, luminance, columns, local, frequency, redness, values[0], values[-1]):
                    buffer.fill(0)
            for buffer in (spots, malar, nz, length, sheen, allowed, guard, *masks):
                if buffer is not None:
                    buffer.fill(0)
        if any(active and count < 64 for active, count in zip(feature_active, counts)):
            raise FaceError("The requested extrinsic feature has insufficient visible support.")
        totals /= np.maximum(counts, 1)
        return tuple((crease, spot - surround, cheek - nearby, sheen)
                     for crease, spot, surround, cheek, nearby, sheen in totals)
    finally:
        totals.fill(0)
        counts.fill(0)
        for buffer in (x, abs_x, nx):
            buffer.fill(0)


def require_appearance(goal, final, q):
    if not all(np.isfinite((*goal, *final, *q))):
        raise FaceError("Extrinsic verification received a nonfinite metric.")
    if any(active and abs(observed - expected) > cutoff
           for active, expected, observed, cutoff in zip(q, goal, final, CUTOFFS)):
        raise FaceError("The HD appearance diverges from the frozen extrinsic target.")


def qualification_appearance(neutral_target, scenario_target, neutral_hd, scenario_hd, q):
    """Gate paired qualification captures without requiring a second production render."""
    if not np.isfinite((*neutral_target, *scenario_target, *neutral_hd, *scenario_hd, *q)).all():
        raise FaceError("Paired extrinsic qualification received a nonfinite metric.")
    low_signal = []
    for i, active in enumerate(q):
        if not active:
            continue
        expected = scenario_target[i] - neutral_target[i]
        measured = scenario_hd[i] - neutral_hd[i]
        if abs(expected) < .004:
            low_signal.append(i)
            if abs(measured - expected) > CUTOFFS[i]:
                raise FaceError("A low-signal extrinsic feature gained excess HD contrast.")
        elif not .5 <= measured / expected <= 1.5:
            raise FaceError("The HD change does not preserve the strength and direction of the frozen feature.")
    return tuple(low_signal)


def verify_detail(source, target, candidate, source_geometry, detector, session, roll, framing,
                  progress=lambda _: None, extrinsic=None, light=0., appearance_probe=False):
    h, w = target.shape[:2]
    # Undo display-only rotation and zoom for all geometry and region comparisons.
    undo = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), roll / 100, 2 ** (-framing / 2000))
    warp = lambda image, matrix: cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR)
    with ExitStack() as owned:
        flat_target = warp(target, undo)
        owned.callback(flat_target.fill, 0)
        flat_candidate = warp(candidate, undo)
        owned.callback(flat_candidate.fill, 0)
        source_points, _ = source_geometry
        goal_points, goal_pose = landmarks(detector, flat_target)
        owned.callback(goal_points.fill, 0)
        candidate_points, candidate_pose = landmarks(detector, flat_candidate)
        owned.callback(candidate_points.fill, 0)
        separation = reference_separation(source_points)

        def check_shape(points, pose, label):
            rms = geometry_drift(goal_points, goal_pose, points, pose, separation)
            if rms > MAX_CRANIAL_RMS:
                raise FaceError(f"{label} cranial drift {rms:.6f} exceeded {MAX_CRANIAL_RMS:.3f}.")
            # Compare contour positions after optical alignment, against the exact frozen target.
            matrix = transform(points[list(ANCHORS)], goal_points[list(ANCHORS)])
            contour = points[list(OVAL)] @ matrix[:, :2].T + matrix[:, 2]
            if np.sqrt(np.mean(np.sum((contour - goal_points[list(OVAL)]) ** 2, axis=1))) / separation > .11:
                raise FaceError("The generated contour diverges from the frozen target.")
            gaze = points[[468, 473]] @ matrix[:, :2].T + matrix[:, 2]
            gaze_delta = np.linalg.norm(gaze - goal_points[[468, 473]], axis=1) / separation
            return matrix, rms, gaze_delta

        registration, rms, gaze = check_shape(candidate_points, candidate_pose, "candidate")
        progress(f"trace candidate cranial_rms={rms:.6f} gaze_delta={gaze[0]:.6f},{gaze[1]:.6f}")
        reference = descriptor(session, source, source_points)
        owned.callback(reference.fill, 0)
        embedding = descriptor(session, flat_candidate, candidate_points)
        try:
            candidate_similarity = float(reference @ embedding)
            require_identity(candidate_similarity)
            progress(f"trace candidate sface={candidate_similarity:.6f}")
        finally:
            embedding.fill(0)
        # Resample the candidate once, in the displayed target's pixel coordinates.
        inv = cv2.invertAffineTransform(undo)
        as_square = lambda m: np.vstack((m, [0, 0, 1]))
        registered = warp(candidate, (as_square(inv) @ as_square(registration) @ as_square(undo))[:2])
        owned.callback(registered.fill, 0)
        display = goal_points[list(OVAL)] @ inv[:, :2].T + inv[:, 2]
        valid = cv2.fillConvexPoly(np.zeros((h, w), np.uint8),
                                  cv2.convexHull(np.rint(display).astype(np.int32)), 1)
        # Preserve the complete eye rims, glabella and nasal bridge, and lip
        # boundaries. Thin isolated disks leave the surrounding detection cues
        # exposed to high-frequency variation even when the anchor pixel is exact.
        optical_regions = ((33, 133, 159, 145, 468), (263, 362, 386, 374, 473),
                           (55, 133, 6, 197, 168, 362, 285), (61, 291, 0, 17, 13, 14))
        protected = [goal_points[list(region)] @ inv[:, :2].T + inv[:, 2] for region in optical_regions]
        full_detail, supported = detail_composite(target, registered, valid.astype(bool), protected)
        owned.callback(full_detail.fill, 0)
        flat_support = warp(supported.astype(np.float32), undo) > 0
        if appearance_probe:
            # Pair both frozen frames on an identical support from the unchanged
            # synthetic source. Independently verify each target's runtime ROI.
            pair_support = cv2.fillConvexPoly(np.zeros((h, w), np.uint8),
                                             cv2.convexHull(np.rint(source_points[list(OVAL)]).astype(np.int32)), 1)
            for indices in optical_regions:
                cv2.fillConvexPoly(pair_support,
                                   cv2.convexHull(np.rint(source_points[list(indices)]).astype(np.int32)), 0)
            owned.callback(pair_support.fill, 0)

        def report_pair(frame):
            if not appearance_probe:
                return
            flattened = warp(frame, undo)
            try:
                goal, final = appearance_features(flat_target, flattened, source_points, pair_support, (1, 1, 1, 1), light)
                progress("trace paired_appearance=" + json.dumps({"target": goal, "hd": final}, separators=(",", ":")))
            finally:
                flattened.fill(0)

        marginal = None
        # Back off generated detail while keeping every geometric,
        # identity and minimum-contribution check on the published image.
        for gain in (1., .6, .36, .22, .13, .08):
            output = (full_detail.copy() if gain == 1 else
                      linear_to_srgb(srgb_to_linear(full_detail) * gain + srgb_to_linear(target) * (1. - gain)))
            try:
                with ExitStack() as trial:
                    flattened = warp(output, undo)
                    trial.callback(flattened.fill, 0)
                    final_points, final_pose = landmarks(detector, flattened)
                    trial.callback(final_points.fill, 0)
                    _, rms, gaze = check_shape(final_points, final_pose, "composite")
                    final_embedding = descriptor(session, flattened, final_points)
                    try:
                        final_similarity = float(reference @ final_embedding)
                        require_identity(final_similarity)
                    finally:
                        final_embedding.fill(0)
                    if not np.array_equal(output[~supported], target[~supported]):
                        raise FaceError("HD detail altered protected pixels.")
                    detail_energy = regional_checks(source, flat_target, flattened, goal_points, flat_support)
                    if extrinsic is not None:
                        goal, final = appearance_features(flat_target, flattened, goal_points, flat_support, extrinsic, light)
                        require_appearance(goal, final, extrinsic)
                    geometry = f"trace composite cranial_rms={rms:.6f} gaze_delta={gaze[0]:.6f},{gaze[1]:.6f}"
                    identity = f"trace composite sface={final_similarity:.6f} regional_detail_energy={detail_energy:.6f} gain={gain:.2f}"
                    if rms <= PREFERRED_COMPOSITE_RMS:
                        progress(geometry)
                        progress(identity)
                        report_pair(output)
                        return output
                    if marginal is None:
                        # Preserve an accepted frame while trying a larger margin.
                        marginal = output, geometry, identity
                        owned.callback(output.fill, 0)
                    else:
                        output.fill(0)
            except FaceError as error:
                output.fill(0)
                failure = error
                progress(f"trace rejected composite gain={gain:.2f}: {error}")
            except BaseException:
                output.fill(0)
                raise
        if marginal is not None:
            output, geometry, identity = marginal
            progress(geometry)
            progress(identity)
            report_pair(output)
            return output.copy()
        raise failure
