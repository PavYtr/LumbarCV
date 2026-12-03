"""Wedge compression normal to the selected vertebra's lower endplate."""

import cv2
import numpy as np
from mmcv.transforms import BaseTransform
from mmpose.registry import TRANSFORMS

from .vertebrae_crop import KEYPOINT_NAMES


class _CompressionField:
    """Continuous piecewise-linear-in-local-y bijection, with a rigid frame.

    Endplate graphs use their measured slopes within their own x spans and
    constant endpoint continuation elsewhere. Thus lateral tissue never uses
    an unbounded extrapolation. Breakpoints suffice to validate the affine
    height/gap functions exactly, including between image columns.
    """

    def __init__(self, top, bottom, upper, margin_ratio, origin, basis):
        self.top, self.bottom, self.upper = top, bottom, upper
        self.origin, self.basis = origin, basis
        self.left = min(top[:, 0].min(), bottom[:, 0].min())
        self.right = max(top[:, 0].max(), bottom[:, 0].max())
        self.margin = (self.right - self.left) * margin_ratio
        self.knots = np.unique(np.r_[top[:, 0], bottom[:, 0], upper[:, 0],
                                    self.left - self.margin,
                                    self.right + self.margin])
        self.knots = self.knots[(self.knots >= self.left - self.margin) &
                                (self.knots <= self.right + self.margin)]
        self.displacements = np.zeros(2)

    @staticmethod
    def line(plate, x):
        order = np.argsort(plate[:, 0])
        return np.interp(x, plate[order, 0], plate[order, 1])

    def weight(self, x):
        distance = np.maximum(self.left - x, x - self.right)
        t = np.clip(1 - distance / self.margin, 0, 1)
        return t * t * (3 - 2 * t)

    def boundaries(self, x):
        # All computations outside support use its valid endpoint geometry;
        # the weight there is zero. Each measured line also clamps to its own
        # endpoints, including U when the upper vertebra is wider than this one.
        bounded_x = np.clip(x, self.left - self.margin, self.right + self.margin)
        u = self.line(self.upper, bounded_x)
        t = self.line(self.top, bounded_x)
        b = self.line(self.bottom, bounded_x)
        order = np.argsort(self.top[:, 0])
        d = np.interp(x, self.top[order, 0], self.displacements[order])
        return u, t, b, d * self.weight(x)

    def to_local(self, points):
        return (np.asarray(points, dtype=np.float64) - self.origin) @ self.basis.T

    def to_global(self, points):
        return np.asarray(points, dtype=np.float64) @ self.basis + self.origin

    def support_polygon(self):
        """All corners of the bounded piecewise-affine support in global xy."""
        u, _, b, _ = self.boundaries(self.knots)
        return self.to_global(np.vstack((np.c_[self.knots, u],
                                         np.c_[self.knots, b])))

    def valid_source(self, image_shape):
        height, width = image_shape[:2]
        u, t, b, _ = self.boundaries(self.knots)
        support = self.support_polygon()
        # The image rectangle is convex. Checking all support breakpoints
        # covers every local strip, including its rotated lateral margins.
        return bool(np.all(np.isfinite([u, t, b])) and
                    np.isfinite(support).all() and
                    np.all(support >= 0) and
                    np.all(support <= [width - 1, height - 1]) and
                    np.all(t - u > 1e-6) and np.all(b - t > 1e-6))

    def valid_compression(self, min_height_ratio):
        u, t, b, d = self.boundaries(self.knots)
        # Inside the body span all terms are piecewise affine. In the lateral
        # margins T, B and unweighted d are constant; smoothstep only reduces
        # d. U can vary, but its source gap is positive and d >= 0 only expands
        # it. These checks cover the entire continuous domain.
        return bool(np.isfinite(d).all() and np.all(d >= 0) and
                    np.all(b - t - d > 1e-6) and
                    np.all(b - t - d >= min_height_ratio * (b - t)) and
                    np.all(t + d - u > 1e-6))

    def map_y(self, x, y, inverse=False):
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        u, t, b, d = self.boundaries(x)
        new_t = t + d
        split = new_t if inverse else t
        # Only evaluate divisions on a valid field. Both branches have
        # positive slope; values at U and B are fixed from either side.
        gap = (y >= u) & (y < split)
        body = (y >= split) & (y <= b)
        result = y.copy()
        gap_scale = (t - u) / (new_t - u) if inverse else (new_t - u) / (t - u)
        body_scale = (b - t) / (b - new_t) if inverse else (b - new_t) / (b - t)
        result = np.where(gap, u + (y - u) * gap_scale, result)
        result = np.where(body, b + (y - b) * body_scale, result)
        # Exact identity outside support, including floating point pixels.
        return np.where((d != 0) & np.isfinite(y), result, y)

    def map_xy(self, x, y, inverse=False):
        """Map global coordinates without rotating/resampling an image.

        Adding the local normal displacement to the original coordinates
        preserves exact identity outside support and at stationary boundaries.
        The frame conjugates the local bijection; its Jacobian determinant is
        the positive local y scale, even when the image is mirrored.
        """
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        dx, dy = x - self.origin[0], y - self.origin[1]
        local_x = dx * self.basis[0, 0] + dy * self.basis[0, 1]
        local_y = dx * self.basis[1, 0] + dy * self.basis[1, 1]
        delta = self.map_y(local_x, local_y, inverse=inverse) - local_y
        # Suppress roundoff from rigid coordinate conversion at fixed plates.
        tolerance = 64 * np.finfo(np.float64).eps * (1 + np.abs(local_y))
        delta = np.where(np.abs(delta) <= tolerance, 0, delta)
        return (x + delta * self.basis[1, 0],
                y + delta * self.basis[1, 1])

    def neighbors_stationary(self, points, visible, level):
        """Check complete annotated edges, not just vertices, against support."""
        for other in range(6):
            if other == level:
                continue
            indices = list(range(4 * other, min(4 * other + 4, 22)))
            if not np.all(visible[indices] > 0):
                # Without a complete adjacent outline its safety is unknown.
                return False
            polygon = points[indices if other == 5 else
                             [indices[i] for i in (0, 1, 3, 2)], :2]
            if not np.isfinite(polygon).all():
                return False
            for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
                xs = self.knots[(self.knots > min(a[0], b[0])) &
                                (self.knots < max(a[0], b[0]))]
                xs = np.r_[a[0], xs, b[0]]
                if abs(a[0] - b[0]) < 1e-6:
                    ys = np.array([a[1], b[1]])
                    xs = np.array([a[0], b[0]])
                else:
                    ys = a[1] + (xs - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
                u, _, bottom, _ = self.boundaries(xs)
                active = ((xs >= self.left - self.margin) &
                          (xs <= self.right + self.margin))
                if np.any(active & ((ys > u + 1e-6) if other < level
                                    else (ys < bottom - 1e-6))):
                    return False
        return True


@TRANSFORMS.register_module()
class VertebraeCompression(BaseTransform):
    """Compress one uniformly chosen L1--L5 without rotating its lower plate.

    Run after LoadImage, before bbox/crop calculation, TopdownAffine and
    GenerateTarget. Expects one instance with (1, 22, D), D >= 2 keypoints;
    visibility may be (1, 22), (1, 22, 1) or (1, 22, 2). Only img and xy are
    changed. Anatomical front/back follows TF/TB names even after reflection.

    The origin is the lower plate midpoint; local x runs BF -> BB along it.
    Local y is its perpendicular pointing from the upper to the lower plate.
    Height B(x)-T(x), endplate graphs, margins and all safety checks use this
    local frame. Both global coordinates can change. One inverse cv2.remap
    samples the original image, with no intermediate image rotation.
    L1 uses U=T-0.5*min(B-T), parallel to its top plate, without adding labels.
    Unsafe or incomplete source geometry is skipped. Compression parameters
    are retried for the same selected vertebra, never a different vertebra.
    Endplate endpoint continuation is clamped in x; the top stays straight
    between its measured endpoints. Lateral margins use cubic smoothstep.
    """

    def __init__(self, p=1.0, compression_range=(0.10, 0.40),
                 opposite_compression_ratio_range=(0.0, 0.4),
                 anterior_probability=0.8, lateral_margin_ratio=0.3,
                 min_height_ratio=0.5, max_attempts=10):
        super().__init__()
        for name, value in (('p', p), ('anterior_probability', anterior_probability)):
            if not np.isscalar(value) or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{name} must be finite and in [0, 1]')
            setattr(self, name, float(value))
        for name, bounds in (('compression_range', compression_range),
                             ('opposite_compression_ratio_range',
                              opposite_compression_ratio_range)):
            try:
                bounds = np.asarray(bounds, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{name} must be a pair in [0, 1)') from exc
            if (bounds.shape != (2,) or not np.isfinite(bounds).all() or
                    not 0 <= bounds[0] <= bounds[1] < 1):
                raise ValueError(f'{name} must be an ascending pair in [0, 1)')
            setattr(self, name, tuple(bounds))
        if not np.isfinite(lateral_margin_ratio) or lateral_margin_ratio <= 0:
            raise ValueError('lateral_margin_ratio must be finite and positive')
        if not np.isfinite(min_height_ratio) or not 0 < min_height_ratio <= 1:
            raise ValueError('min_height_ratio must be in (0, 1]')
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, (int, np.integer)) or max_attempts < 1:
            raise ValueError('max_attempts must be a positive integer')
        self.lateral_margin_ratio = float(lateral_margin_ratio)
        self.min_height_ratio = float(min_height_ratio)
        self.max_attempts = int(max_attempts)

    def _geometry(self, points, visible, level, image_shape):
        height, width = image_shape[:2]
        indices = [KEYPOINT_NAMES.index(f'L{level + 1}{suffix}')
                   for suffix in ('TF', 'TB', 'BF', 'BB')]
        required = indices + ([] if level == 0 else [4 * level - 2, 4 * level - 1])
        xy = points[:, :2].astype(np.float64)
        labelled = visible > 0
        if (not np.all(visible[required] > 0) or
                not np.isfinite(xy[labelled]).all() or
                np.any(xy[labelled] < 0) or
                np.any(xy[labelled, 0] > width - 1) or
                np.any(xy[labelled, 1] > height - 1)):
            return None
        top_global, bottom_global = xy[indices[:2]], xy[indices[2:]]
        origin = bottom_global.mean(axis=0)
        tangent = bottom_global[1] - bottom_global[0]
        length = np.linalg.norm(tangent)
        if not np.isfinite(length) or length < 1e-6:
            return None
        axis_x = tangent / length
        axis_y = np.array([-axis_x[1], axis_x[0]])
        toward_bottom = (origin - top_global.mean(axis=0)) @ axis_y
        if abs(toward_bottom) < 1e-6:
            return None
        if toward_bottom < 0:
            axis_y = -axis_y
        basis = np.stack((axis_x, axis_y))
        local = (xy - origin) @ basis.T
        top, bottom = local[indices[:2]], local[indices[2:]].copy()
        bottom[:, 1] = 0  # The measured lower plate defines the exact x axis.
        upper = local[[4 * level - 2, 4 * level - 1]] if level else top.copy()
        for plate in (top, bottom, upper):
            if abs(plate[1, 0] - plate[0, 0]) < 1e-6:
                return None
        # Opposite endplates must retain anatomical F/B correspondence in x.
        if (top[1, 0] - top[0, 0]) * (bottom[1, 0] - bottom[0, 0]) <= 0:
            return None
        if level == 0:
            xs = np.unique(np.r_[top[:, 0], bottom[:, 0]])
            local_height = (_CompressionField.line(bottom, xs) -
                            _CompressionField.line(top, xs))
            upper[:, 1] -= 0.5 * local_height.min()
        field = _CompressionField(top, bottom, upper, self.lateral_margin_ratio,
                                  origin, basis)
        if (not field.valid_source(image_shape) or
                not field.neighbors_stationary(local, visible, level)):
            return None
        return field

    @staticmethod
    def _remap(image, field):
        height, width = image.shape[:2]
        support = field.support_polygon()
        low, high = support.min(axis=0), support.max(axis=0)
        left, top = np.maximum(0, np.floor(low)).astype(int)
        right, bottom = np.minimum([width, height], np.ceil(high) + 1).astype(int)
        x = np.arange(left, right, dtype=np.float64)[None, :]
        y = np.arange(top, bottom, dtype=np.float64)[:, None]
        source_x, source_y = field.map_xy(x, y, inverse=True)
        map_x, map_y = source_x.astype(np.float32), source_y.astype(np.float32)
        warped = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        region = image[top:bottom, left:right]
        warped = warped.reshape(region.shape)
        # Preserve every pixel whose analytic inverse is the identity exactly.
        unchanged = (source_x == x) & (source_y == y)
        warped[unchanged] = region[unchanged]
        output = image.copy()
        output[top:bottom, left:right] = warped
        return output

    def transform(self, results):
        if np.random.random() >= self.p:
            return results
        if results.get('transformed_keypoints') is not None:
            raise ValueError('VertebraeCompression must precede TopdownAffine')
        if any(results.get(name) is None for name in ('img', 'keypoints', 'keypoints_visible')):
            return results
        points = np.asarray(results['keypoints'])
        visibility = np.asarray(results['keypoints_visible'])
        if points.ndim != 3 or points.shape[1] != 22 or points.shape[2] < 2:
            return results
        if points.shape[0] != 1:
            raise ValueError('VertebraeCompression expects one top-down instance')
        if visibility.shape not in ((1, 22), (1, 22, 1), (1, 22, 2)):
            return results
        visible = visibility[0] if visibility.ndim == 2 else visibility[0, :, 0]
        level = np.random.randint(5)
        field = self._geometry(points[0], visible, level, results['img'].shape)
        if field is None:
            return results
        local_height = field.line(field.bottom, field.top[:, 0]) - field.top[:, 1]
        for _ in range(self.max_attempts):
            anterior = np.random.random() < self.anterior_probability
            main = np.random.uniform(*self.compression_range)
            opposite = main * np.random.uniform(*self.opposite_compression_ratio_range)
            ratios = np.array([main, opposite] if anterior else [opposite, main])
            field.displacements = local_height * ratios
            if not field.valid_compression(self.min_height_ratio):
                continue
            updated = points.astype(np.result_type(points.dtype, np.float32), copy=True)
            xy = points[0, :, :2]
            finite = np.isfinite(xy).all(axis=1)
            new_x, new_y = field.map_xy(xy[finite, 0], xy[finite, 1])
            updated[0, finite, :2] = np.stack((new_x, new_y), axis=-1)
            results['img'] = self._remap(results['img'], field)
            results['keypoints'] = updated
            return results
        return results
