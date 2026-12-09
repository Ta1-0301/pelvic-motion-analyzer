import math
from types import SimpleNamespace
import unittest

import numpy as np

from form_analyzer import FormAnalyzer, joint_angle


def point(x, y, visibility=1, presence=1):
    return SimpleNamespace(x=x, y=y, z=0, visibility=visibility, presence=presence)


def pose():
    points = [point(.5, .5) for _ in range(33)]
    for a, b, y in ((11, 12, .15), (23, 24, .4), (25, 26, .65), (27, 28, .9)):
        points[a], points[b] = point(.4, y), point(.6, y)
    return points


class FormGeometryTests(unittest.TestCase):
    def test_front_horizontal_and_changed_height(self):
        p = pose()
        analyzer = FormAnalyzer()
        first = analyzer.analyze(p, 1000, 500, 0)
        self.assertEqual(first.raw['pelvic_obliquity_abs_deg'], 0)
        p[24] = point(.6, .45)
        second = analyzer.analyze(p, 1000, 500, 33)
        self.assertAlmostEqual(second.raw['pelvic_obliquity_signed_deg'], math.degrees(math.atan2(25, 200)))
        self.assertEqual(second.raw['shoulder_tilt_deg'], 0)
        self.assertTrue(math.isfinite(second.raw['knee_right_minus_left_x']))
        self.assertNotIn('trunk_lean_deg', second.raw)

    def test_sign_follows_anatomical_hip_not_screen_order(self):
        p = pose()
        p[24] = point(.6, .45)
        a = FormAnalyzer().analyze(p, 1000, 500, 0)
        reflected = [point(1-v.x, v.y) for v in p]  # same anatomical indices
        b = FormAnalyzer().analyze(reflected, 1000, 500, 0)
        self.assertAlmostEqual(a.raw['pelvic_obliquity_signed_deg'], b.raw['pelvic_obliquity_signed_deg'])
        self.assertGreater(a.raw['pelvic_obliquity_signed_deg'], 0)
        p[24] = point(.6, .35)
        self.assertLess(FormAnalyzer().analyze(p, 1000, 500, 0).raw['pelvic_obliquity_signed_deg'], 0)

    def test_side_straight_and_right_angle_joints(self):
        p = pose()
        value = FormAnalyzer('side').analyze(p, 1000, 500, 0)
        self.assertEqual(value.raw['trunk_lean_deg'], 0)
        for key in ('left_hip_angle_deg', 'right_hip_angle_deg', 'left_knee_angle_deg', 'right_knee_angle_deg'):
            self.assertAlmostEqual(value.raw[key], 180)
        p[25] = point(.7, .4)
        p[27] = point(.7, .8)
        value = FormAnalyzer('side').analyze(p, 1000, 500, 0)
        self.assertAlmostEqual(value.raw['left_hip_angle_deg'], 90)
        self.assertAlmostEqual(value.raw['left_knee_angle_deg'], 90)
        self.assertNotIn('pelvic_obliquity_abs_deg', value.raw)

    def test_trunk_facing_and_ten_degrees(self):
        p = pose()
        dx = math.tan(math.radians(10))*(.4-.15)*500/1000
        p[11], p[12] = point(.4+dx, .15), point(.6+dx, .15)
        right = FormAnalyzer('side', facing='right').analyze(p, 1000, 500, 0)
        left = FormAnalyzer('side', facing='left').analyze(p, 1000, 500, 0)
        self.assertAlmostEqual(right.raw['trunk_lean_deg'], 10)
        self.assertAlmostEqual(left.raw['trunk_lean_deg'], -10)

    def test_missing_low_confidence_and_degenerate_return_nan(self):
        self.assertTrue(math.isnan(joint_angle(None, [0, 0], [1, 1])))
        self.assertTrue(math.isnan(joint_angle([0, 0], [0, 0], [1, 1])))
        p = pose()
        p[25] = point(.4, .65, presence=.1)
        value = FormAnalyzer('side').analyze(p, 1000, 500, 0)
        self.assertTrue(math.isnan(value.raw['left_knee_angle_deg']))
        self.assertTrue(math.isfinite(value.raw['right_knee_angle_deg']))
        value = FormAnalyzer('front').analyze(None, 1000, 500, 0)
        self.assertTrue(all(math.isnan(v) for v in value.raw.values()))
        self.assertTrue(any('OUT OF FRAME' in warning for warning in value.warnings))

    def test_window_excursion_uses_range_and_expires(self):
        analyzer = FormAnalyzer('side', excursion_window_s=.2)
        p = pose()
        self.assertTrue(math.isnan(analyzer.analyze(p, 1000, 500, 0).raw['vertical_excursion_normalized']))
        p[23], p[24] = point(.4, .45), point(.6, .45)
        self.assertAlmostEqual(analyzer.analyze(p, 1000, 500, 100).raw['vertical_excursion_normalized'], .05)
        p[23], p[24] = point(.4, .42), point(.6, .42)
        self.assertAlmostEqual(analyzer.analyze(p, 1000, 500, 300).raw['vertical_excursion_normalized'], .03)

    def test_jump_rejection_keeps_originals(self):
        analyzer = FormAnalyzer(jump_speed=2)
        p = pose()
        analyzer.analyze(p, 1000, 500, 0)
        p[24] = point(.9, .8)
        value = analyzer.analyze(p, 1000, 500, 33)
        self.assertTrue(math.isnan(value.raw['pelvic_obliquity_abs_deg']))
        self.assertIsNone(value.landmarks[24])
        self.assertIs(value.original_landmarks[24], p[24])
        self.assertTrue(any('JUMP' in warning for warning in value.warnings))

    def test_roll_correction(self):
        p = pose()
        theta = math.radians(10)
        rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        rotated = []
        for v in p:
            x, y = rotation @ (np.array([v.x*1000, v.y*500])-[500, 250])+[500, 250]
            rotated.append(point(x/1000, y/500))
        value = FormAnalyzer(camera_roll_deg=10).analyze(rotated, 1000, 500, 0)
        self.assertAlmostEqual(value.raw['pelvic_obliquity_abs_deg'], 0, places=9)
        value = FormAnalyzer('side', camera_roll_deg=10).analyze(rotated, 1000, 500, 0)
        self.assertAlmostEqual(value.raw['trunk_lean_deg'], 0, places=9)

    def test_smoothing_mode_reset_and_pause_origin(self):
        analyzer = FormAnalyzer(window=3)
        p = pose()
        analyzer.analyze(p, 1000, 500, 0)
        p[24] = point(.6, .45)
        value = analyzer.analyze(p, 1000, 500, 33)
        self.assertAlmostEqual(value.smoothed['pelvic_obliquity_abs_deg'], value.raw['pelvic_obliquity_abs_deg']/2)
        origin = analyzer.origin_x
        analyzer.reset_temporal()
        self.assertEqual(analyzer.origin_x, origin)
        analyzer.set_mode('side')
        self.assertEqual(analyzer.filters, {})
        self.assertIsNone(analyzer.origin_x)
        value = analyzer.analyze(p, 1000, 500, 66)
        self.assertNotIn('pelvic_obliquity_abs_deg', value.raw)
        self.assertIn('trunk_lean_deg', value.raw)
        value = FormAnalyzer(window=1).analyze(p, 1000, 500, 0)
        self.assertEqual(value.raw['pelvic_obliquity_abs_deg'], value.smoothed['pelvic_obliquity_abs_deg'])


if __name__ == '__main__':
    unittest.main()
