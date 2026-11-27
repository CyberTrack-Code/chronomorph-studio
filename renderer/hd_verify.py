"""Independent CPU verification and bounded linear-light detail transfer."""
import cv2
import numpy as np

from .math_core import ANCHORS, MAX_CRANIAL_RMS, FaceError, cranial_fit, native_pose, reference_separation, shape_metrics

FIVE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                 [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)
OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
        378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
REGIONS = ((116, 123, 147, 187, 205), (345, 352, 376, 411, 425), (33, 133, 159, 145),
           (263, 362, 386, 374), (61, 291, 0, 17), (172, 397, 152, 199), (10, 67, 297, 9))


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
    return points, native_pose(result.facial_transformation_matrixes[0], points)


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
    tensor = np.ascontiguousarray(crop.transpose(2, 0, 1)[None], dtype=np.float32)
    crop.fill(0)
    try:
        raw, = session.run(["fc1"], {"data": tensor})
        vector = raw.astype(np.float64).reshape(-1)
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


def detail_composite(target, generated, valid):
    t, g = srgb_to_linear(target), srgb_to_linear(generated)
    edges = cv2.Canny(target, 55, 110)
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
    if max(energy) < .00035 or not np.array_equal(output[~supported], target[~supported]):
        raise FaceError("Local HD detail did not clear the contribution or background check.")


def verify_detail(source, target, candidate, source_geometry, detector, session, roll, framing):
    h, w = target.shape[:2]
    # Undo display-only rotation and zoom for all geometry and region comparisons.
    undo = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), roll / 100, 2 ** (-framing / 2000))
    warp = lambda image, matrix: cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR)
    flat_target, flat_candidate = warp(target, undo), warp(candidate, undo)
    source_points, source_pose = source_geometry
    goal_points, goal_pose = landmarks(detector, flat_target)
    candidate_points, candidate_pose = landmarks(detector, flat_candidate)
    separation = reference_separation(source_points)

    def check_shape(points, pose):
        rms, _ = shape_metrics(goal_points, goal_pose, points, pose, .008)
        if rms * reference_separation(goal_points) / separation > MAX_CRANIAL_RMS:
            raise FaceError("HD cranial drift exceeded the engineering limit.")
        # Compare contour positions after optical alignment, against the exact frozen target.
        matrix = transform(points[list(ANCHORS)], goal_points[list(ANCHORS)])
        contour = points[list(OVAL)] @ matrix[:, :2].T + matrix[:, 2]
        if np.sqrt(np.mean(np.sum((contour - goal_points[list(OVAL)]) ** 2, axis=1))) / separation > .11:
            raise FaceError("The generated contour diverges from the frozen target.")
        return matrix

    registration = check_shape(candidate_points, candidate_pose)
    reference = descriptor(session, source, source_points)
    try:
        embedding = descriptor(session, flat_candidate, candidate_points)
        try:
            if float(reference @ embedding) < .55:
                raise FaceError("The generated face failed the engineering SFace check.")
        finally:
            embedding.fill(0)
        # Resample the candidate once, in the displayed target's pixel coordinates.
        inv = cv2.invertAffineTransform(undo)
        as_square = lambda m: np.vstack((m, [0, 0, 1]))
        registered = warp(candidate, (as_square(inv) @ as_square(registration) @ as_square(undo))[:2])
        display = goal_points[list(OVAL)] @ inv[:, :2].T + inv[:, 2]
        valid = cv2.fillConvexPoly(np.zeros((h, w), np.uint8),
                                  cv2.convexHull(np.rint(display).astype(np.int32)), 1)
        output, supported = detail_composite(target, registered, valid.astype(bool))
        flattened = warp(output, undo)
        try:
            final_points, final_pose = landmarks(detector, flattened)
            check_shape(final_points, final_pose)
            final_embedding = descriptor(session, flattened, final_points)
            try:
                if float(reference @ final_embedding) < .55:
                    raise FaceError("The composite failed the engineering SFace check.")
            finally:
                final_embedding.fill(0)
            if not np.array_equal(output[~supported], target[~supported]):
                raise FaceError("HD detail altered protected pixels.")
            flat_support = warp(supported.astype(np.float32), undo) > 0
            regional_checks(source, flat_target, flattened, goal_points, flat_support)
            return output
        except BaseException:
            output.fill(0)
            raise
        finally:
            registered.fill(0)
            flattened.fill(0)
    finally:
        reference.fill(0)
        flat_candidate.fill(0)
        flat_target.fill(0)
