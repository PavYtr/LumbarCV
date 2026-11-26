"""Check the anatomical meaning of V2 signs under reflection and rotation."""
import unittest
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from augmentations.vertebrae_crop import KEYPOINT_NAMES
from augmentations.vertebrae_shift_v2 import EXPECTED_MOVING_MASKS, VertebraeShiftV2
from tools.analyze_vertebrae_shifts import PAIR_INDICES, relative_shift


class VertebraeShiftV2DirectionTests(unittest.TestCase):
    def test_ranges_move_upper_landmarks_in_anatomical_direction(self):
        for mirrored in (False, True):
            for angle in (-35, 0, 35):
                for positive in (False, True):
                    with self.subTest(mirrored=mirrored, angle=angle,
                                      positive=positive):
                        points = np.array(
                            [[x, y] for y in np.linspace(20, 70, 11)
                             for x in (40, 60)], dtype=np.float32)
                        if mirrored:
                            points[:, 0] = 100 - points[:, 0]
                        radians = np.deg2rad(angle)
                        rotation = np.array([
                            [np.cos(radians), -np.sin(radians)],
                            [np.sin(radians), np.cos(radians)]])
                        points = ((points - 50) @ rotation.T + 50).astype(np.float32)
                        data = dict(img=np.zeros((100, 100, 3), np.uint8),
                                    keypoints=points[None].copy(),
                                    keypoints_visible=np.ones((1, 22), np.float32))
                        # Distinct fixed ranges verify which range is sampled.
                        transform = VertebraeShiftV2(
                            prob=1, negative_shift_ratio_range=(.1, .1),
                            positive_shift_ratio_range=(.2, .2))
                        with patch('numpy.random.randint', side_effect=[0, int(positive)]):
                            out = transform(data)
                        front_to_back = points[1] - points[0]
                        expected = (-.2 if positive else .1) * front_to_back
                        displacement = out['keypoints'][0] - points
                        np.testing.assert_allclose(
                            displacement[:4], np.tile(expected, (4, 1)), atol=1e-5)
                        np.testing.assert_array_equal(displacement[4:], 0)


class VertebraeShiftV2AnatomyTests(unittest.TestCase):
    @staticmethod
    def points():
        return np.array([[x, y] for y in np.linspace(20, 70, 11)
                         for x in (40, 60)], dtype=np.float32)

    def run_shift(self, points, visible=None, gap=0, sign=1):
        if visible is None:
            visible = np.ones((1, 22), np.float32)
        data = dict(img=np.zeros((100, 100), np.uint8),
                    keypoints=points[None].copy(), keypoints_visible=visible.copy())
        transform = VertebraeShiftV2(prob=1, negative_shift_ratio_range=(.1, .1),
                                     positive_shift_ratio_range=(.2, .2))
        with patch('numpy.random.randint', side_effect=[gap, int(sign > 0)]) as draw, \
                patch.object(transform, '_slide_image', side_effect=lambda image, upper, delta: image) as pixels:
            out = transform.transform(data)
        self.assertEqual(draw.call_count, 2)  # One gap and one direction, no resampling.
        return out, pixels.call_count

    def test_precomputed_masks_follow_names_for_each_gap(self):
        for gap, mask in enumerate(EXPECTED_MOVING_MASKS):
            expected_names = {f'L{level}{plate}{side}' for level in range(1, gap+2)
                              for plate in ('T', 'B') for side in ('F', 'B')}
            self.assertEqual({name for name, moving in zip(KEYPOINT_NAMES, mask) if moving}, expected_names)
        self.assertFalse(EXPECTED_MOVING_MASKS.flags.writeable)

    def test_all_gaps_remain_rigid_under_rotations_and_reflections(self):
        for gap in range(5):
            for mirrored in (False, True):
                for angle in (-35, 0, 35):
                    for sign in (-1, 1):
                        with self.subTest(gap=gap, mirrored=mirrored, angle=angle, sign=sign):
                            points = self.points()
                            if mirrored:
                                points[:, 0] = 100-points[:, 0]
                            radians = np.deg2rad(angle)
                            rotation = np.array([[np.cos(radians), -np.sin(radians)],
                                                 [np.sin(radians), np.cos(radians)]])
                            points = ((points-50) @ rotation.T+50).astype(np.float32)
                            out, calls = self.run_shift(points, gap=gap, sign=sign)
                            self.assertEqual(calls, 1)
                            after = out['keypoints'][0]
                            mask = EXPECTED_MOVING_MASKS[gap]
                            delta = after-points
                            np.testing.assert_allclose(delta[mask], np.tile(delta[mask][0], (mask.sum(), 1)), atol=1e-5)
                            np.testing.assert_array_equal(delta[~mask], 0)
                            np.testing.assert_allclose(
                                np.linalg.norm(after[1::2].astype(float)-after[::2], axis=1),
                                np.linalg.norm(points[1::2].astype(float)-points[::2], axis=1), atol=1e-5)
                            for level, (p, a, b) in enumerate(PAIR_INDICES):
                                if level != gap:
                                    self.assertAlmostEqual(relative_shift(points[p], points[[a,b]]),
                                                           relative_shift(after[p], after[[a,b]]), places=6)

    def test_wrong_nondefining_point_rejects_cut_beyond_selected_four(self):
        points = self.points()
        points[18, 1] = 22  # L5BF is now on the cranial side of the L1/L2 cut.
        origin, _, normal = VertebraeShiftV2._cut(points, np.ones(22), 0)
        np.testing.assert_array_equal(((points-origin) @ normal < 0)[2:6], [True,True,False,False])
        for labelled in (1, 2):
            with self.subTest(visibility=labelled):
                visible = np.ones((1,22), np.float32)
                visible[0,18] = labelled
                out, calls = self.run_shift(points, visible)
                np.testing.assert_array_equal(out['keypoints'][0], points)
                self.assertEqual(calls, 0)

    def test_unlabelled_mismatch_is_ignored_for_all_visibility_shapes(self):
        points = self.points()
        points[18,1] = 22
        for shape in ((1,22), (1,22,1), (1,22,2)):
            with self.subTest(shape=shape):
                visible = np.ones(shape, np.float32)
                if len(shape)==2:
                    visible[0,18] = 0
                else:
                    visible[0,18,0] = 0
                out, calls = self.run_shift(points, visible)
                self.assertEqual(calls, 1)
                self.assertTrue(np.any(out['keypoints'][0,:4] != points[:4]))
                np.testing.assert_array_equal(out['keypoints_visible'], visible)

    def test_point_on_cut_is_stationary_and_rejected_if_expected_to_move(self):
        for index, reject in ((0, True), (6, False)):
            points = self.points()
            origin, _, _ = VertebraeShiftV2._cut(points, np.ones(22), 0)
            points[index] = origin
            out, calls = self.run_shift(points)
            self.assertEqual(calls, int(not reject))
            np.testing.assert_array_equal(out['keypoints'][0,index], points[index])

    def test_1308_l3_l4_crossing_endplates_skip_without_resampling(self):
        fixture = json.loads((Path(__file__).parent/'fixtures/vertebrae_shift_v2_1308.json').read_text())
        points = np.array(fixture['keypoints'], np.float32).reshape(22,3)[:,:2]
        origin, _, normal = VertebraeShiftV2._cut(points, np.ones(22), 2)
        np.testing.assert_array_equal(((points-origin) @ normal < 0)[10:14], [True,False,False,True])
        for sign in (-1, 1):
            data = dict(img=np.broadcast_to(np.uint8(0), (fixture['height'],fixture['width'])),
                        keypoints=points[None].copy(), keypoints_visible=np.ones((1,22),np.float32))
            original_image = data['img']
            original_points = data['keypoints']
            transform = VertebraeShiftV2(prob=1)
            with patch('numpy.random.randint', side_effect=[2, int(sign>0)]) as draw, \
                    patch.object(transform, '_slide_image') as pixels:
                out = transform.transform(data)
            self.assertEqual(draw.call_args_list, [unittest.mock.call(5), unittest.mock.call(2)])
            pixels.assert_not_called()
            self.assertIs(out, data)
            self.assertIs(out['img'], original_image)
            self.assertIs(out['keypoints'], original_points)
            np.testing.assert_array_equal(out['keypoints'][0], points)


if __name__ == '__main__':
    unittest.main()
