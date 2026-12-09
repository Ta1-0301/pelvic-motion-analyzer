import math
from types import SimpleNamespace
import unittest

from pelvis_analyzer import PelvisAnalyzer, calculate_pelvic_angle


def point(x, y, visibility=1.0, presence=1.0):
    return SimpleNamespace(x=x, y=y, visibility=visibility, presence=presence)


def landmarks(left, right):
    result = [None] * 33
    result[23], result[24] = left, right
    return result


class PelvisAngleTests(unittest.TestCase):
    def test_horizontal_is_zero(self):
        self.assertEqual(calculate_pelvic_angle(point(.3, .5), point(.7, .5), 1280, 720), 0.0)

    def test_ten_degrees_uses_pixel_aspect_ratio(self):
        dy = math.tan(math.radians(10)) * (.4 * 1280) / 720
        angle = calculate_pelvic_angle(point(.3, .4), point(.7, .4 + dy), 1280, 720)
        self.assertAlmostEqual(angle, 10, places=8)

    def test_mirror_invariant(self):
        a, b = point(.3, .4), point(.7, .55)
        expected = calculate_pelvic_angle(a, b, 1280, 720)
        self.assertAlmostEqual(calculate_pelvic_angle(point(1-a.x, a.y), point(1-b.x, b.y), 1280, 720), expected)
        self.assertAlmostEqual(calculate_pelvic_angle(b, a, 1280, 720), expected)

    def test_invalid_landmarks(self):
        for invalid in (None, point(.3, .5, .1), point(.3, .5, presence=.1), point(float('nan'), .5), point(1.2, .5)):
            with self.subTest(invalid=invalid):
                self.assertIsNone(calculate_pelvic_angle(invalid, point(.7, .5), 1280, 720))

    def test_small_horizontal_distance(self):
        self.assertIsNone(calculate_pelvic_angle(point(.5, .3), point(.501, .6), 1280, 720))
        self.assertIsNone(calculate_pelvic_angle(point(.5, .3), point(.5, .6), 1280, 720))

    def test_invalid_dimensions(self):
        self.assertIsNone(calculate_pelvic_angle(point(.3, .5), point(.7, .5), 0, 720))

    def test_median_rejects_isolated_outlier(self):
        analyzer = PelvisAnalyzer(window=3)
        for i, dy in enumerate((0, 0, .3)):
            value = analyzer.analyze(landmarks(point(.3, .4), point(.7, .4 + dy)), 1000, 1000, i * 33)
        self.assertGreater(value.raw_deg, 30)
        self.assertEqual(value.smoothed_deg, 0)

    def test_invalid_clears_filter(self):
        analyzer = PelvisAnalyzer()
        analyzer.analyze(landmarks(point(.3, .4), point(.7, .6)), 1000, 1000, 0)
        invalid = analyzer.analyze(None, 1000, 1000, 33)
        self.assertFalse(invalid.valid)
        self.assertIsNone(invalid.smoothed_deg)
        valid = analyzer.analyze(landmarks(point(.3, .4), point(.7, .4)), 1000, 1000, 66)
        self.assertEqual(valid.smoothed_deg, 0)

    def test_gap_resets_smoothing(self):
        analyzer = PelvisAnalyzer()
        analyzer.analyze(landmarks(point(.3, .4), point(.7, .6)), 1000, 1000, 0)
        valid = analyzer.analyze(landmarks(point(.3, .4), point(.7, .4)), 1000, 1000, 1000)
        self.assertEqual(valid.smoothed_deg, 0)


if __name__ == '__main__':
    unittest.main()
