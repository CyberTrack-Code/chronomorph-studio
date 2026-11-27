import math
import unittest

import numpy as np
from math_core import FaceError, Pose, cosine, edit_gate, identity_allowed, native_pose, shape_metrics


class VerificationTests(unittest.TestCase):
    def test_euler_and_native_ipd(self):
        yaw = math.radians(10)
        c, s = math.cos(yaw), math.sin(yaw)
        pose = np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, -20], [0, 0, 0, 1.]])
        points = np.zeros((478, 2))
        points[362, 0] = 55
        points[473, 0] = 90
        self.assertAlmostEqual(native_pose(pose, points).yaw, 10)
        points[473, 0] = 0
        self.assertAlmostEqual(native_pose(pose, points).yaw, 10)
        points[362, 0] = 54
        points[473, 0] = 89
        with self.assertRaises(FaceError):
            native_pose(pose, points)
        points[362, 0] = 55
        pose[1, 1] = -1
        with self.assertRaises(FaceError):
            native_pose(pose, points)

    def test_gate_rejects_noop_overedit_and_copy(self):
        gates = {"age": {"mde": 4, "drift": 2, "tolerance": 4}}
        self.assertEqual(edit_gate({"age": 32}, {"age": 32}, {"age": 55}, gates), {"under"})
        self.assertEqual(edit_gate({"age": 32}, {"age": 31}, {"age": 32}, gates), {"no_edit"})
        self.assertEqual(edit_gate({"age": 32}, {"age": 70}, {"age": 55}, gates), {"over"})
        self.assertEqual(edit_gate({"age": 32}, {"age": 54}, {"age": 55}, gates), set())
        x = np.ones(512)
        self.assertAlmostEqual(cosine(x, x), 1, places=6)
        self.assertFalse(identity_allowed(cosine(x, x), .60, .99))
        self.assertTrue(identity_allowed(.8, .60, .99))
        self.assertFalse(identity_allowed(float("nan"), .60, .99))

    def test_invalid_calibration_and_geometry_fail_closed(self):
        gates = {"age": {"mde": 4, "drift": 2, "tolerance": 4}}
        self.assertEqual(edit_gate({"age": 32}, {"age": 28}, {"age": float("nan")}, gates), {"quality"})
        gates["age"]["tolerance"] = -1
        self.assertEqual(edit_gate({"age": 32}, {"age": 50}, {"age": 50}, gates), {"quality"})
        pose = Pose(0, 0, 0, 90)
        landmarks = np.zeros((478, 2))
        with self.assertRaises(FaceError):
            shape_metrics(landmarks, pose, landmarks, pose, float("nan"))
        self.assertAlmostEqual(cosine(np.full(512, 1e250), np.full(512, 1e-250)), 1, places=6)

    def test_held_out_cranial_error_ignores_gaze_and_mobile_soft_tissue(self):
        pose = Pose(0, 0, 0, 100)
        source = np.zeros((478, 2))
        source[[133, 362, 6, 197]] = [[20, 30], [60, 30], [40, 25], [42, 47]]
        angle = .32
        rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        target = 1.4 * (source @ rotation.T) + [7, -11]
        target[327] += 300
        target[468] += 200
        rms, worst = shape_metrics(source, pose, target, pose, .01)
        self.assertAlmostEqual(rms, 0)
        self.assertAlmostEqual(worst, 0)
        target[197, 0] += 5
        self.assertGreater(shape_metrics(source, pose, target, pose, .01)[0], .035)
        target[:, 0] *= -1
        with self.assertRaises(FaceError):
            shape_metrics(source, pose, target, pose, .01)
