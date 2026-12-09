import math
from types import SimpleNamespace
import unittest

from src.posture_analysis import FramePose, analyze_postures


_SIDE_INDICES = {
    'left': dict(shoulder=11, hip=23, knee=25, ankle=27, heel=29, toe=31),
    'right': dict(shoulder=12, hip=24, knee=26, ankle=28, heel=30, toe=32),
}
_HIP = 'hip_relative_position'
_TRUNK = 'trunk_angle_deg'


def pose(frame_id, *, side='left', facing='right', hip_offset=0.0,
         shoulder_offset=0.0, leg_length=0.30, width=800, height=600,
         timestamp_s=None):
    """Build a pose in image-width units and then normalize its landmarks."""
    landmarks = [None] * 33
    sign = 1 if facing == 'right' else -1
    for visible_side, indices in _SIDE_INDICES.items():
        # Keep the opposite side usable but give it different measurements.
        hip_x = 0.5 + (hip_offset if visible_side == side else -0.07)
        shoulder_dx = shoulder_offset if visible_side == side else -0.05
        points = {
            'hip': (hip_x, 0.20),
            'knee': (hip_x, 0.20 + leg_length / 2),
            'ankle': (hip_x, 0.20 + leg_length),
            'shoulder': (hip_x + shoulder_dx, 0.05),
            'heel': (0.46, 0.51),
            'toe': (0.54, 0.51),
        }
        for name, (x, y) in points.items():
            landmarks[indices[name]] = SimpleNamespace(
                x=0.5 + sign * (x - 0.5), y=y * width / height, z=-0.02,
                visibility=0.95, presence=0.9,
            )
    return FramePose(
        frame_id=frame_id, timestamp_s=frame_id / 10 if timestamp_s is None else timestamp_s,
        width=width, height=height, landmarks=landmarks,
    )


def row_for(rows, **fields):
    row, = [row for row in rows if all(row[key] == value for key, value in fields.items())]
    return row


class PostureAnalysisTests(unittest.TestCase):
    def test_identical_neutral_and_anterior_have_zero_deltas(self):
        for neutral in ('n', 'NeUtRaL'):
            with self.subTest(neutral=neutral):
                result = analyze_postures({
                    neutral: [pose(0, hip_offset=0.03, shoulder_offset=0.04)],
                    'Anterior': [pose(1, hip_offset=0.03, shoulder_offset=0.04)],
                }, visible_side='left', facing='right')
                for rows in (result.summary, result.frames):
                    self.assertEqual(len(rows), 2)
                    for row in rows:
                        self.assertAlmostEqual(row[_HIP], 0.10)
                        self.assertAlmostEqual(row[_TRUNK], math.degrees(math.atan2(0.04, 0.15)))
                        self.assertAlmostEqual(row['hip_displacement_percent'], 0.0)
                        self.assertAlmostEqual(row['trunk_delta_deg'], 0.0)
                        self.assertIsNone(row['pelvic_angle_deg'])

    def test_anterior_and_posterior_signs_for_each_side_and_facing(self):
        for side in _SIDE_INDICES:
            for facing in ('left', 'right'):
                with self.subTest(side=side, facing=facing):
                    result = analyze_postures({
                        'N': [pose(0, side=side, facing=facing)],
                        'Forward trial': [pose(1, side=side, facing=facing,
                                               hip_offset=0.06, shoulder_offset=0.03)],
                        'Backward trial': [pose(2, side=side, facing=facing,
                                                hip_offset=-0.06, shoulder_offset=-0.03)],
                    }, visible_side=side, facing=facing)
                    angle = math.degrees(math.atan2(0.03, 0.15))
                    for posture, sign in (('Forward trial', 1), ('Backward trial', -1)):
                        for rows in (result.summary, result.frames):
                            row = row_for(rows, posture=posture)
                            self.assertAlmostEqual(row[_HIP], sign * 0.20)
                            self.assertAlmostEqual(row['hip_displacement_percent'], sign * 20.0)
                            self.assertAlmostEqual(row[_TRUNK], sign * angle)
                            self.assertAlmostEqual(row['trunk_delta_deg'], sign * angle)

    def test_missing_or_invalid_selected_landmarks_only_disable_dependent_metric(self):
        neutral = pose(0)
        missing_shoulder = pose(1)
        missing_shoulder.landmarks[_SIDE_INDICES['left']['shoulder']] = None
        outside_heel = pose(2)
        outside_heel.landmarks[_SIDE_INDICES['left']['heel']].x = -0.1
        low_presence_heel = pose(3)
        low_presence_heel.landmarks[_SIDE_INDICES['left']['heel']].presence = 0.0
        low_visibility_shoulder = pose(4)
        low_visibility_shoulder.landmarks[_SIDE_INDICES['left']['shoulder']].visibility = 0.0
        result = analyze_postures({
            'N': [neutral],
            'Trial': [missing_shoulder, outside_heel, low_presence_heel, low_visibility_shoulder],
        }, visible_side='left', facing='right')

        for frame_id, valid, invalid in ((1, _HIP, _TRUNK), (2, _TRUNK, _HIP),
                                          (3, _TRUNK, _HIP), (4, _HIP, _TRUNK)):
            with self.subTest(frame_id=frame_id):
                row = row_for(result.frames, frame_id=frame_id)
                self.assertAlmostEqual(row[valid], 0.0)
                self.assertIsNone(row[invalid])
                self.assertIsNone(row[f'{invalid}_smoothed'])
                if frame_id in (1, 2):
                    self.assertIn('missing' if frame_id == 1 else 'out_of_frame', row['quality_flags'])

        summary = row_for(result.summary, posture='Trial')
        self.assertEqual(summary['total_frame_count'], 4)
        self.assertEqual(summary['valid_frame_count'], 2)
        self.assertAlmostEqual(summary['valid_frame_fraction'], 0.5)
        for metric in (_HIP, _TRUNK):
            self.assertEqual(summary[f'{metric}_valid_count'], 2)
            self.assertAlmostEqual(summary[f'{metric}_stddev'], 0.0)
            self.assertIn(f'{metric}_detection_confidence', summary)

    def test_near_zero_neutral_leg_length_does_not_disable_trunk(self):
        result = analyze_postures({
            'Neutral': [pose(0, leg_length=1e-12)],
            'Anterior': [pose(1, hip_offset=0.03, shoulder_offset=0.03)],
        }, visible_side='left', facing='right')

        for rows in (result.summary, result.frames):
            row = row_for(rows, posture='Anterior')
            self.assertIsNone(row[_HIP])
            self.assertIsNone(row['hip_displacement_percent'])
            angle = math.degrees(math.atan2(0.03, 0.15))
            self.assertAlmostEqual(row[_TRUNK], angle)
            self.assertAlmostEqual(row['trunk_delta_deg'], angle)

    def test_deltas_use_neutral_raw_medians_and_median_leg_reference(self):
        result = analyze_postures({
            'Neutral': [pose(0, leg_length=0.20),
                        pose(1, leg_length=0.30, hip_offset=0.03, shoulder_offset=0.03),
                        pose(2, leg_length=0.50, hip_offset=0.09, shoulder_offset=0.09)],
            'Test': [pose(3, hip_offset=0.06, shoulder_offset=0.06),
                     pose(4, hip_offset=0.09, shoulder_offset=0.12),
                     pose(5, hip_offset=0.105, shoulder_offset=0.16)],
        }, visible_side='left', facing='right')
        self.assertAlmostEqual(result.reference_leg_length_px, 240.0)

        def angle(dx):
            return math.degrees(math.atan2(dx, 0.15))

        neutral_hip = 0.10
        neutral_angle = angle(0.03)
        neutral = row_for(result.summary, posture='Neutral')
        self.assertAlmostEqual(neutral[_HIP], neutral_hip)
        self.assertAlmostEqual(neutral[_TRUNK], neutral_angle)
        for frame_id, hip, trunk in ((3, 0.20, angle(0.06)), (4, 0.30, angle(0.12)),
                                     (5, 0.35, angle(0.16))):
            row = row_for(result.frames, frame_id=frame_id)
            self.assertAlmostEqual(row[_HIP], hip)
            self.assertAlmostEqual(row['hip_displacement_percent'], 100 * (hip - neutral_hip))
            self.assertAlmostEqual(row['trunk_delta_deg'], trunk - neutral_angle)
        trial = row_for(result.summary, posture='Test')
        trial_hip = 0.30
        trial_angle = angle(0.12)
        self.assertAlmostEqual(trial[_HIP], trial_hip)
        self.assertAlmostEqual(trial[_TRUNK], trial_angle)
        self.assertAlmostEqual(trial['hip_displacement_percent'], 100 * (trial_hip - neutral_hip))
        self.assertAlmostEqual(trial['trunk_delta_deg'], trial_angle - neutral_angle)

    def test_aspect_ratio_and_resolution_preserve_width_unit_geometry(self):
        result = analyze_postures({
            'Neutral': [pose(0, width=800, height=600),
                        pose(1, width=1600, height=1200),
                        pose(2, width=1200, height=1200)],
            'Trial': [pose(3, width=800, height=600, hip_offset=0.06, shoulder_offset=0.05),
                      pose(4, width=1600, height=1200, hip_offset=0.06, shoulder_offset=0.05),
                      pose(5, width=1200, height=1200, hip_offset=0.06, shoulder_offset=0.05)],
        }, visible_side='left', facing='right')
        self.assertAlmostEqual(result.reference_leg_length_px, 240.0)

        for frame_id in (3, 4, 5):
            with self.subTest(frame_id=frame_id):
                row = row_for(result.frames, frame_id=frame_id)
                self.assertAlmostEqual(row[_HIP], 0.20)
                self.assertAlmostEqual(row[_TRUNK], math.degrees(math.atan2(0.05, 0.15)))

    def test_landmark_export_keeps_normalized_values_and_validity(self):
        frame = pose(0, width=1600, height=1200)
        hip = frame.landmarks[_SIDE_INDICES['left']['hip']]
        heel = frame.landmarks[_SIDE_INDICES['left']['heel']]
        hip.z = -0.12
        heel.z = -0.21
        heel.x = -0.1
        result = analyze_postures({'N': [frame]}, visible_side='left', facing='right')

        for point, valid in ((hip, True), (heel, False)):
            row = row_for(result.landmarks, frame_id=0, z=point.z)
            self.assertEqual(row['posture'], 'N')
            self.assertAlmostEqual(row['x'], point.x)
            self.assertAlmostEqual(row['y'], point.y)
            self.assertAlmostEqual(row['visibility'], point.visibility)
            self.assertAlmostEqual(row['presence'], point.presence)
            self.assertEqual(row['valid'], valid)
            if valid:
                self.assertAlmostEqual(row['x_px'], point.x * frame.width)
                self.assertAlmostEqual(row['y_px'], point.y * frame.height)

    def test_gap_resets_hip_and_trunk_smoothing(self):
        result = analyze_postures({
            'N': [pose(0)],
            'Trial': [pose(1, timestamp_s=0.1),
                      pose(2, timestamp_s=0.2),
                      pose(3, timestamp_s=0.3, hip_offset=0.03, shoulder_offset=0.03),
                      pose(4, timestamp_s=0.9, hip_offset=0.06, shoulder_offset=0.05)],
        }, visible_side='left', facing='right', smoothing_window=3)

        before_gap = row_for(result.frames, frame_id=3)
        after_gap = row_for(result.frames, frame_id=4)
        for metric in (_HIP, _TRUNK):
            self.assertLess(before_gap[f'{metric}_smoothed'], before_gap[metric])
            self.assertGreater(after_gap[metric], 0.0)
            self.assertAlmostEqual(after_gap[f'{metric}_smoothed'], after_gap[metric])

    def test_foot_drift_is_advisory_but_a_foot_jump_invalidates_hip(self):
        start, drift, jump, recovery = (pose(i) for i in range(1, 5))
        ids = _SIDE_INDICES['left']
        for frame in (drift, jump, recovery):
            for name in ('heel', 'toe'):
                point = frame.landmarks[ids[name]]
                point.x += 0.04
                del point.presence
        jump.landmarks[ids['heel']].x += 0.35
        result = analyze_postures({'N': [pose(0)], 'Trial': [start, drift, jump, recovery]},
                                  visible_side='left', facing='right', jump_speed=1.0)
        drift_row = row_for(result.frames, frame_id=2)
        self.assertIn('foot_movement', drift_row['quality_flags'])
        self.assertAlmostEqual(drift_row[_HIP], -0.04 / 0.30)
        self.assertAlmostEqual(drift_row[f'{_HIP}_detection_confidence'], 0.9)
        jump_row = row_for(result.frames, frame_id=3)
        self.assertIn('jump', jump_row['quality_flags'])
        self.assertIsNone(jump_row[_HIP])
        self.assertIsNone(jump_row[f'{_HIP}_smoothed'])
        self.assertAlmostEqual(jump_row[_TRUNK], 0.0)
        heel = row_for(result.landmarks, frame_id=3, landmark_id=ids['heel'])
        self.assertFalse(heel['valid'])
        self.assertIsNone(heel['presence'])
        recovered = row_for(result.frames, frame_id=4)
        self.assertNotIn('jump', recovered['quality_flags'])
        self.assertAlmostEqual(recovered[f'{_HIP}_smoothed'], recovered[_HIP])

    def test_foot_repositioned_between_intervals_warns_even_if_stationary_within_each(self):
        shifted = pose(1)
        for key in ('heel', 'toe'):
            shifted.landmarks[_SIDE_INDICES['left'][key]].x += 0.04
        result = analyze_postures({'N': [pose(0)], 'A': [shifted]}, visible_side='left', facing='right')
        self.assertIn('A: median foot position differs from Neutral by more than 2% of image width.', result.warnings)
        self.assertNotIn('foot_movement', result.frames[1]['quality_flags'])
        self.assertEqual(result.summary[1]['hip_relative_position_valid_fraction'], 1.0)


if __name__ == '__main__':
    unittest.main()
