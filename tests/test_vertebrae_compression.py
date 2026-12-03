"""Continuous geometry, inverse resampling and top-down integration checks."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from mmcv.transforms import Compose
from mmengine.config import Config
from mmpose.registry import TRANSFORMS
from mmpose.utils import register_all_modules

from augmentations.vertebrae_compression import VertebraeCompression


def sample(tilted=False, mirrored=False):
    points = []
    for level in range(5):
        y = 30 + 36 * level
        points.extend([[50, y], [100, y + (8 if tilted else 0)],
                       [48, y + 22], [102, y + 22 + (4 if tilted else 0)]])
    points.extend([[50, 210], [100, 210]])
    points = np.array(points, np.float32)
    if mirrored:
        points[:, 0] = 160 - points[:, 0]
    # Float image encodes original y, permitting an independent inverse check.
    image = np.broadcast_to(np.arange(240, dtype=np.float32)[:, None], (240, 160)).copy()
    return dict(img=image, keypoints=points[None],
                keypoints_visible=np.ones((1, 22), np.float32),
                bbox=np.array([[0, 0, 159, 239]], np.float32))


def rotated_sample(angle, mirrored=False):
    """Rotate annotations analytically; synthesize a fresh coordinate image."""
    data = sample()
    theta = np.deg2rad(angle)
    rotation = np.array([[np.cos(theta), -np.sin(theta)],
                         [np.sin(theta), np.cos(theta)]])
    points = (data['keypoints'][0].astype(float) - [75, 120]) @ rotation.T + 180
    normal = np.array([-np.sin(theta), np.cos(theta)])
    tangent = rotation[:, 0].copy()
    if mirrored:
        points[:, 0] = 360 - points[:, 0]
        normal[0], tangent[0] = -normal[0], -tangent[0]
    y, x = np.indices((360, 360), dtype=np.float32)
    data.update(keypoints=points[None], img=np.stack((x, y, .25*x + .75*y), axis=-1),
                bbox=np.array([[0, 0, 359, 359]], np.float32))
    return data, tangent, normal


class CompressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        register_all_modules()

    def field(self, level=2, tilted=True, mirrored=False):
        data = sample(tilted, mirrored)
        transform = VertebraeCompression()
        field = transform._geometry(data['keypoints'][0],
                                    data['keypoints_visible'][0], level,
                                    data['img'].shape)
        self.assertIsNotNone(field)
        heights = field.line(field.bottom, field.top[:, 0]) - field.top[:, 1]
        field.displacements = heights * [.35, .07]
        self.assertTrue(field.valid_compression(.5))
        return data, field

    def test_anterior_posterior_all_levels_tilts_and_reflections(self):
        for level in range(5):
            for tilted in (False, True):
                for mirrored in (False, True):
                    for anterior in (False, True):
                        with self.subTest(level=level, tilted=tilted,
                                          mirrored=mirrored, anterior=anterior):
                            data = sample(tilted, mirrored)
                            original = copy.deepcopy(data)
                            transform = VertebraeCompression(
                                compression_range=(.3, .3),
                                opposite_compression_ratio_range=(.2, .2),
                                anterior_probability=float(anterior))
                            with patch('numpy.random.randint', return_value=level):
                                out = transform(data)
                            before = original['keypoints'][0]
                            after = out['keypoints'][0]
                            field = transform._geometry(before, np.ones(22), level,
                                                        original['img'].shape)
                            indices = [4 * level, 4 * level + 1]
                            local_before = field.to_local(before)
                            local_after = field.to_local(after)
                            height = (field.line(field.bottom, local_before[indices, 0]) -
                                      local_before[indices, 1])
                            expected = height * ([.3, .06] if anterior else [.06, .3])
                            np.testing.assert_allclose(local_after[indices, 1] - local_before[indices, 1], expected, atol=1e-5)
                            stationary = np.ones(22, bool)
                            stationary[indices] = False
                            np.testing.assert_array_equal(after[stationary], before[stationary])
                            np.testing.assert_allclose(local_after[:, 0], local_before[:, 0], atol=1e-5)
                            np.testing.assert_array_equal(out['bbox'], original['bbox'])
                            np.testing.assert_array_equal(out['keypoints_visible'], original['keypoints_visible'])

    def test_continuous_positive_heights_and_strict_monotonicity(self):
        _, field = self.field()
        x = np.linspace(field.left - field.margin - 1,
                        field.right + field.margin + 1, 401)
        u, t, b, d = field.boundaries(x)
        self.assertTrue(np.all(b - t - d >= .5 * (b - t)))
        self.assertTrue(np.all(t + d > u))
        self.assertTrue(np.all(b > t + d))
        y = np.linspace(-250, 50, 2401)[:, None]
        mapped = field.map_y(x[None], y)
        self.assertTrue(np.all(np.diff(mapped, axis=0) > 0))
        for source, target in ((u, u), (t, t + d), (b, b)):
            np.testing.assert_allclose(field.map_y(x, source), target, atol=1e-12)
            for epsilon in (-1e-7, 1e-7):
                np.testing.assert_allclose(field.map_y(x, source + epsilon), target, atol=3e-7)
        for edge in (field.left - field.margin, field.left,
                     field.right, field.right + field.margin):
            ys = np.linspace(-40, 10, 100)
            np.testing.assert_allclose(field.map_y(edge - 1e-7, ys),
                                       field.map_y(edge + 1e-7, ys), atol=1e-6)

    def test_forward_inverse_both_orders_and_straight_top(self):
        _, field = self.field()
        rng = np.random.default_rng(42)
        x, y = rng.uniform(-100, 100, 10000), rng.uniform(-250, 50, 10000)
        np.testing.assert_allclose(field.map_y(x, field.map_y(x, y), inverse=True), y, atol=1e-12)
        np.testing.assert_allclose(field.map_y(x, field.map_y(x, y, inverse=True)), y, atol=1e-12)
        xs = np.linspace(field.top[:, 0].min(), field.top[:, 0].max(), 501)
        new_top = field.map_y(xs, field.line(field.top, xs))
        np.testing.assert_allclose(new_top, np.linspace(new_top[0], new_top[-1], 501), atol=1e-12)

    def test_image_keypoints_agree_with_inverse_coordinates(self):
        data, field = self.field()
        out = VertebraeCompression._remap(data['img'], field)
        y, x = np.indices(out.shape)
        _, expected = field.map_xy(x, y, inverse=True)
        # OpenCV INTER_LINEAR quantizes its interpolation weights to 1/32.
        np.testing.assert_allclose(out, expected, atol=1/64 + 5e-5)
        mapped_points = field.map_y(field.top[:, 0], field.top[:, 1])
        np.testing.assert_allclose(field.map_y(field.top[:, 0], mapped_points, inverse=True), field.top[:, 1])
        # All image rows on and below B and above U, and all outside columns,
        # must retain their exact original values.
        local = field.to_local(np.stack((x, y), axis=-1))
        lx, ly = local[..., 0], local[..., 1]
        u, _, b, _ = field.boundaries(lx)
        outside = (field.weight(lx) == 0) | (ly <= u) | (ly >= b)
        np.testing.assert_array_equal(out[outside], data['img'][outside])

    def test_actual_landmark_marker_follows_forward_map(self):
        data, field = self.field(tilted=False)
        image = np.zeros_like(data['img'], dtype=np.uint8)
        x, y = 75, 110
        cv2.circle(image, (x, y), 2, 255, -1)
        out = VertebraeCompression._remap(image, field)
        new_x, new_y = field.map_xy(x, y)
        self.assertGreater(out[int(round(float(new_y))), int(round(float(new_x)))], 150)

    def test_invalid_source_skips_without_sampling_compression(self):
        variants = []
        for kind in ('crossing', 'vertical', 'nan', 'gap', 'neighbor', 'outside', 'missing'):
            data = sample()
            p = data['keypoints'][0]
            if kind == 'crossing':
                p[8, 1] = p[10, 1] + 1
            elif kind == 'vertical':
                p[9, 0] = p[8, 0]
            elif kind == 'nan':
                p[8, 1] = np.nan
            elif kind == 'gap':
                p[6:8, 1] = p[8:10, 1] + 1
            elif kind == 'neighbor':
                p[4:6, 1] = p[8:10, 1] + 1
            elif kind == 'outside':
                p[8, 0] = -1
            else:
                data['keypoints_visible'][0, 8] = 0
            variants.append((kind, data))
        for kind, data in variants:
            with self.subTest(kind=kind), patch('numpy.random.randint', return_value=2) as choose, patch('numpy.random.uniform') as draw:
                image, points = data['img'], data['keypoints']
                out = VertebraeCompression()(data)
                self.assertIs(out['img'], image)
                self.assertIs(out['keypoints'], points)
                choose.assert_called_once_with(5)
                draw.assert_not_called()

    def test_l1_virtual_boundary_and_insufficient_clearance(self):
        _, field = self.field(level=0)
        xs = field.knots
        u, t, _, _ = field.boundaries(xs)
        np.testing.assert_allclose(t - u, (t - u)[0])
        data = sample()
        data['keypoints'][0, :2, 1] -= 29
        with patch('numpy.random.randint', return_value=0):
            image = data['img']
            self.assertIs(VertebraeCompression()(data)['img'], image)

    def test_lateral_invalid_gap_rejected_and_clamped_continuation(self):
        data = sample()
        # Positive gap at the left top endpoint, but crossing before the
        # selected body's wider lower plate endpoint.
        data['keypoints'][0, 6:8] = [[40, 110], [100, 90]]
        transform = VertebraeCompression()
        self.assertIsNone(transform._geometry(data['keypoints'][0], np.ones(22), 2, data['img'].shape))
        _, field = self.field()
        x = np.array([field.left - field.margin, field.left,
                      field.right, field.right + field.margin])
        u, t, b, _ = field.boundaries(x)
        for line in (t, b):
            self.assertEqual(line[0], line[1])
            self.assertEqual(line[2], line[3])
        np.testing.assert_array_equal(u, field.line(field.upper, x))

    def test_retry_same_level_then_success_or_exact_noop(self):
        data = sample()
        original = copy.deepcopy(data)
        transform = VertebraeCompression(compression_range=(.1, .9), max_attempts=3)
        with patch('numpy.random.randint', return_value=3) as choose, patch('numpy.random.uniform', side_effect=[.8, .2, .2, .2]) as draws:
            transform(data)
            choose.assert_called_once_with(5)
            self.assertEqual(draws.call_count, 4)
            self.assertFalse(np.array_equal(data['keypoints'], original['keypoints']))
        data = sample()
        image, points = data['img'], data['keypoints']
        with patch('numpy.random.randint', return_value=3) as choose, patch('numpy.random.uniform', side_effect=[.8, .2] * 3) as draws:
            transform(data)
            choose.assert_called_once_with(5)
            self.assertEqual(draws.call_count, 6)
            self.assertIs(data['img'], image)
            self.assertIs(data['keypoints'], points)

    def test_all_points_visibility_channels_and_extra_coordinates(self):
        for shape in ((1, 22), (1, 22, 1), (1, 22, 2)):
            data = sample()
            data['keypoints_visible'] = np.ones(shape, np.float32)
            data['keypoints'] = np.concatenate((data['keypoints'], np.ones((1, 22, 1))), axis=2)
            # Unlabelled auxiliary coordinate in the affected interspace must
            # follow the same field despite not being a defining landmark.
            data['keypoints'][0, 20, :2] = [75, 98]
            data['keypoints_visible'].reshape(22, -1)[20, 0] = 0
            transform = VertebraeCompression(compression_range=(.3, .3))
            # Neighbor safety needs labelled outlines. S1 is unlabelled here,
            # so use a separate direct field to verify the point mapping.
            reference = sample()
            field = transform._geometry(reference['keypoints'][0], np.ones(22), 2, data['img'].shape)
            field.displacements[:] = 5
            with patch('numpy.random.randint', return_value=2), patch.object(transform, '_geometry', return_value=field):
                before = data['keypoints'].copy()
                out = transform(data)
            self.assertNotEqual(out['keypoints'][0, 20, 1], before[0, 20, 1])
            np.testing.assert_array_equal(out['keypoints'][..., 2], before[..., 2])
            self.assertEqual(out['keypoints_visible'].shape, shape)

    def test_seed_reproducibility_and_registration(self):
        transform = Compose([dict(type='VertebraeCompression')])
        np.random.seed(123)
        a = transform(sample())
        np.random.seed(123)
        b = transform(sample())
        np.testing.assert_array_equal(a['img'], b['img'])
        np.testing.assert_array_equal(a['keypoints'], b['keypoints'])
        self.assertIs(TRANSFORMS.get('VertebraeCompression'), VertebraeCompression)

    def test_training_pipeline_preserves_all_22_targets(self):
        root = Path(__file__).resolve().parents[1]
        config = Config.fromfile(str(root / 'configs/rtmpose-m_lumbar-coco2000_fullimage.py'))
        pipeline = Compose([dict(type='VertebraeCompression'), *config.train_pipeline[1:]])
        for level in range(5):
            data = sample(tilted=True)
            data['img'] = np.repeat(data['img'][..., None], 3, axis=2).astype(np.uint8)
            with self.subTest(level=level), patch('numpy.random.randint', return_value=level):
                out = pipeline(data)
                self.assertEqual(tuple(out['inputs'].shape), (3, 512, 256))
                labels = out['data_samples'].gt_instance_labels
                self.assertEqual(tuple(labels.keypoint_x_labels.shape[-2:]), (22, 512))
                self.assertEqual(tuple(labels.keypoint_y_labels.shape[-2:]), (22, 1024))
                self.assertTrue((labels.keypoint_weights > 0).all())
                self.assertTrue((labels.keypoint_x_labels.sum(axis=-1) > 0).all())
                self.assertTrue((labels.keypoint_y_labels.sum(axis=-1) > 0).all())

    def test_probability_zero_and_wrong_pipeline_order(self):
        data = sample()
        with patch('numpy.random.randint') as draw:
            self.assertIs(VertebraeCompression(p=0)(data), data)
            draw.assert_not_called()
        data['transformed_keypoints'] = data['keypoints'].copy()
        with self.assertRaisesRegex(ValueError, 'precede TopdownAffine'):
            VertebraeCompression()(data)

    def test_parameter_validation(self):
        for kwargs in (dict(p=-1), dict(p=np.nan), dict(compression_range=(.4, .1)),
                       dict(compression_range=(0, 1)), dict(compression_range=(np.inf, np.inf)),
                       dict(opposite_compression_ratio_range=(0, 1)),
                       dict(anterior_probability=2), dict(lateral_margin_ratio=0),
                       dict(min_height_ratio=0), dict(min_height_ratio=1.1),
                       dict(max_attempts=0), dict(max_attempts=1.5), dict(max_attempts=True)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                VertebraeCompression(**kwargs)

    def test_local_frame_at_zero_and_plus_minus_15_30_45_degrees(self):
        for angle in (0, -15, 15, -30, 30, -45, 45):
            for mirrored in (False, True):
                for level in range(5):
                    for anterior in (False, True):
                        with self.subTest(angle=angle, mirrored=mirrored,
                                          level=level, anterior=anterior):
                            data, tangent, normal = rotated_sample(angle, mirrored)
                            original = data['keypoints'].copy()
                            transform = VertebraeCompression(
                                compression_range=(.3, .3),
                                opposite_compression_ratio_range=(.2, .2),
                                anterior_probability=float(anterior))
                            field = transform._geometry(original[0], np.ones(22), level,
                                                        data['img'].shape)
                            self.assertIsNotNone(field)
                            np.testing.assert_allclose(field.origin, original[0, 4*level+2:4*level+4].mean(axis=0))
                            np.testing.assert_allclose(field.basis, [tangent, normal], atol=2e-15)
                            np.testing.assert_allclose(field.basis @ field.basis.T, np.eye(2), atol=1e-15)
                            # Count interpolation calls and forbid physical image rotation.
                            with patch('numpy.random.randint', return_value=level), \
                                    patch('cv2.remap', wraps=cv2.remap) as remap, \
                                    patch('cv2.warpAffine', side_effect=AssertionError('intermediate rotation')):
                                out = transform(data)
                            self.assertEqual(remap.call_count, 1)
                            expected = np.zeros((22, 2))
                            ratios = [.3, .06] if anterior else [.06, .3]
                            expected[4*level:4*level+2] = 22 * np.array(ratios)[:, None] * normal
                            np.testing.assert_allclose(out['keypoints'][0] - original[0], expected, atol=1e-12)
                            local_before = field.to_local(original[0])
                            local_after = field.to_local(out['keypoints'][0])
                            np.testing.assert_allclose(local_before[:, 0], local_after[:, 0], atol=1e-12)
                            if angle:
                                self.assertTrue(np.all(np.abs(expected[4*level:4*level+2, 0]) > 0))
                            field.displacements = 22 * np.array(ratios)
                            xs = np.unique(np.r_[field.knots,
                                                np.linspace(field.left-field.margin,
                                                            field.right+field.margin, 301)])
                            u, t, b, d = field.boundaries(xs)
                            self.assertTrue(np.all(b-t-d >= .5*(b-t)))
                            self.assertTrue(np.all(t+d > u))
                            self.assertTrue(np.all(b > t+d))
                            self.assertTrue(np.all(np.diff(field.map_y(xs[None],
                                np.linspace(u.min()-1, 1, 101)[:, None]), axis=0) > 0))
                            # The complete bottom plate, including non-landmark
                            # points, is fixed in global coordinates.
                            bottom = field.to_global(np.c_[np.linspace(*field.bottom[:, 0], 101), np.zeros(101)])
                            bx, by = field.map_xy(bottom[:, 0], bottom[:, 1])
                            np.testing.assert_allclose(np.c_[bx, by], bottom, atol=1e-12)
                            top_x = np.linspace(*field.top[:, 0], 101)
                            top_y = field.map_y(top_x, field.line(field.top, top_x))
                            new_top = field.to_global(np.c_[top_x, top_y])
                            np.testing.assert_allclose(new_top,
                                np.linspace(new_top[0], new_top[-1], 101), atol=1e-12)

    def test_rotated_pixels_landmarks_inverse_and_unchanged_support(self):
        for angle in (0, -15, 15, -30, 30, -45, 45):
            for mirrored in (False, True):
                with self.subTest(angle=angle, mirrored=mirrored):
                    data, _, _ = rotated_sample(angle, mirrored)
                    field = VertebraeCompression()._geometry(
                        data['keypoints'][0], np.ones(22), 2, data['img'].shape)
                    field.displacements = np.array([.35, .07]) * 22
                    out = VertebraeCompression._remap(data['img'], field)
                    y, x = np.indices(out.shape[:2])
                    source_x, source_y = field.map_xy(x, y, inverse=True)
                    # Two independent image channels encode source coordinates.
                    np.testing.assert_allclose(out[..., 0], source_x, atol=1/64 + 5e-5)
                    np.testing.assert_allclose(out[..., 1], source_y, atol=1/64 + 5e-5)
                    fx, fy = field.map_xy(source_x, source_y)
                    np.testing.assert_allclose(fx, x, atol=1e-12)
                    np.testing.assert_allclose(fy, y, atol=1e-12)
                    local = field.to_local(np.stack((x, y), axis=-1))
                    lx, ly = local[..., 0], local[..., 1]
                    u, _, b, _ = field.boundaries(lx)
                    outside = (field.weight(lx) == 0) | (ly <= u) | (ly >= b)
                    np.testing.assert_array_equal(out[outside], data['img'][outside])
                    # Marker rasterized directly at an integer source pixel;
                    # no test image is physically rotated or interpolated.
                    center = np.rint(data['keypoints'][0, 8]).astype(int)
                    marker = np.zeros(out.shape[:2], np.uint8)
                    cv2.circle(marker, tuple(center), 2, 255, -1)
                    transformed = VertebraeCompression._remap(marker, field)
                    mx, my = field.map_xy(*center)
                    iy, ix = np.nonzero(transformed > 150)
                    self.assertGreater(len(ix), 0)
                    self.assertLess(np.linalg.norm([ix.mean()-mx, iy.mean()-my]), 1.5)
                    # The forward keypoint lands on source-encoded pixels of
                    # the original landmark, within raster interpolation error.
                    sx, sy = field.map_xy(mx, my, inverse=True)
                    np.testing.assert_allclose([sx, sy], center, atol=1e-12)

    def test_rotated_invalid_geometry_and_virtual_l1_boundary(self):
        for angle in (0, -15, 15, -30, 30, -45, 45):
            with self.subTest(angle=angle):
                data, _, _ = rotated_sample(angle)
                transform = VertebraeCompression()
                field = transform._geometry(data['keypoints'][0], np.ones(22), 0, data['img'].shape)
                self.assertIsNotNone(field)
                # The virtual line is parallel to T in the local frame.
                np.testing.assert_allclose(field.top[:, 1] - field.upper[:, 1], [11, 11])
                # Cross the top through the stationary bottom in local space.
                broken = field.to_local(data['keypoints'][0])
                broken[0, 1] = 1
                data['keypoints'][0] = field.to_global(broken)
                self.assertIsNone(transform._geometry(data['keypoints'][0], np.ones(22), 0, data['img'].shape))


if __name__ == '__main__':
    unittest.main()
