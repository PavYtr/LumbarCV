#!/usr/bin/env python3
"""Coordinate-only Monte Carlo analysis of the training VertebraeShiftV2.

Run from any directory with the project's mmpose Python environment. The default
run samples one million original train images, uniformly with replacement.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import runpy
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / 'reports/buu_vertebrae_shifts/VertebraeShiftV2_distribution'
CACHE = ROOT / 'output/vertebrae_shift_v2_distribution'
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/vertebrae-shift-matplotlib')
from augmentations.vertebrae_shift_v2 import EXPECTED_MOVING_MASKS, VertebraeShiftV2
from tools.analyze_vertebrae_shifts import (
    LEVELS, PAIR_INDICES, load_images, measure_pair, relative_shift, summarize,
)

DEFAULT_CONFIG = ROOT / 'configs/shift_experiments/rtmpose-m_lumbar-coco2000_shift-tail_shift-v2-grid-crop-fullimage.py'
STATUSES = ('probability_skip', 'zero_ranges', 'invalid_cut', 'zero_delta',
            'invalid_source', 'boundary_blocked', 'invalid_stored', 'applied', 'anatomy_skip')


def slide(points, visible, width, height, transform):
    """V2 geometry, retaining its random draw order, float64 work and storage dtype.

    Only the validated top-down input shape is accepted here. `_cut` is reused
    from V2. Return telemetry without changing the transform or source labels.
    """
    meta = dict(status='probability_skip', gap=-1, sign=0, ratio=0.,
                fraction=1., delta=np.zeros(2), boundary_limited=False)
    if np.random.random() >= transform.prob:
        return points, meta
    if (transform.negative_shift_ratio_range[1] == 0 and
            transform.positive_shift_ratio_range[1] == 0):
        meta['status'] = 'zero_ranges'
        return points, meta
    gap = np.random.randint(5)
    meta['gap'] = gap
    cut = transform._cut(points, visible, gap)
    if cut is None:
        meta['status'] = 'invalid_cut'
        return points, meta
    origin, tangent, normal = cut
    sign = 1 if np.random.randint(2) else -1
    bounds = (transform.positive_shift_ratio_range if sign > 0 else
              transform.negative_shift_ratio_range)
    ratio = np.random.uniform(*bounds)
    delta = -sign * ratio * tangent
    meta.update(sign=sign, ratio=ratio)
    if not np.any(delta):
        meta['status'] = 'zero_delta'
        return points, meta
    xy = points[:, :2].astype(np.float64)
    labelled = visible > 0

    def inside(xy):
        return (np.isfinite(xy).all(axis=1) & (xy[:, 0] >= 0) &
                (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height))

    if not np.all(inside(xy)[labelled]):
        meta['status'] = 'invalid_source'
        return points, meta
    moving = ((xy - origin) @ normal < 0) & np.isfinite(xy).all(axis=1)
    if np.any((moving != EXPECTED_MOVING_MASKS[gap]) & labelled):
        meta['status'] = 'anatomy_skip'
        return points, meta
    moving_labelled = xy[moving & labelled]
    fraction = 1.
    if len(moving_labelled):
        for axis, last_pixel in enumerate((width - 1, height - 1)):
            if delta[axis] > 0:
                fraction = min(fraction, (last_pixel - moving_labelled[:, axis].max()) / delta[axis])
            elif delta[axis] < 0:
                fraction = min(fraction, moving_labelled[:, axis].min() / -delta[axis])
    meta.update(fraction=fraction, boundary_limited=fraction < 1.)
    if fraction <= 0:
        meta['status'] = 'boundary_blocked'
        return points, meta
    delta *= fraction
    shifted = points.astype(np.result_type(points.dtype, np.float32), copy=True)
    shifted[moving, :2] += delta
    if not np.all(inside(shifted[:, :2])[labelled]):
        meta['status'] = 'invalid_stored'
        return points, meta
    meta.update(status='applied', delta=delta)
    return shifted, meta


def measure(points, valid):
    # Use the project's scalar signed metric, without a reimplementation.
    return np.array([relative_shift(points[p], points[[a, b]]) if ok else np.nan
                     for (p, a, b), ok in zip(PAIR_INDICES, valid)])


def verify(points, visibility, sizes, params, seed):
    """Replay identical RNG states through original V2 and coordinate-only V2.

    A broadcast image supplies shape only. Pixel resampling is replaced with
    identity; the original transform's complete landmark logic still executes.
    Include synthetic boundary, missing, degenerate and invalid-label cases.
    """
    rng = np.random.default_rng(seed)
    cases = [(points[i], visibility[i], sizes[i], dict(params, prob=1.))
             for i in rng.integers(len(points), size=320)]
    base = np.array([[x, y] for y in np.linspace(10, 110, 11)
                     for x in (40, 80)], dtype=np.float32)
    for variant in ('normal', 'boundary', 'blocked', 'missing', 'degenerate',
                    'outside', 'nonfinite', 'unlabelled_nonfinite', 'last_subpixel'):
        for sign in (-1, 1):
            p, v = base.copy(), np.ones(22, np.float32)
            if variant == 'boundary':
                p[:4, 0] = (1, 41, 1, 41)
            elif variant == 'blocked':
                p[:2, 0] = (0, 127)
            elif variant == 'missing':
                v[:] = 0
            elif variant == 'degenerate':
                p[:] = 50
            elif variant == 'outside':
                p[0, 0] = -1
            elif variant in ('nonfinite', 'unlabelled_nonfinite'):
                p[0, 0] = np.nan
                if variant == 'unlabelled_nonfinite':
                    v[0] = 0
            elif variant == 'last_subpixel':
                p[0, 0] = 127.5
            par = dict(params, prob=1., negative_shift_ratio_range=(.9, .9) if sign < 0 else (0., 0.),
                       positive_shift_ratio_range=(.9, .9) if sign > 0 else (0., 0.))
            cases.append((p, v, (128, 128), par))
    for prob, bounds in ((0., (.1, .1)), (1., (0., 0.)), (.2, (.1, .1))):
        cases.append((base, np.ones(22), (128, 128), dict(
            prob=prob, negative_shift_ratio_range=bounds, positive_shift_ratio_range=bounds)))
    counts = Counter()
    saved = np.random.get_state()
    try:
        for case, (p, v, (w, h), par) in enumerate(cases):
            transform = VertebraeShiftV2(**par)
            np.random.seed(seed + case)
            state = np.random.get_state()
            actual, meta = slide(p, v, w, h, transform)
            next_draw = np.random.random()
            np.random.set_state(state)
            image = np.broadcast_to(np.uint8(0), (int(h), int(w)))
            data = dict(img=image, keypoints=p[None].copy(), keypoints_visible=v[None].copy())
            with patch.object(transform, '_slide_image', side_effect=lambda image, upper, delta: image):
                expected = transform.transform(data)['keypoints'][0]
            np.testing.assert_array_equal(actual, expected)
            assert np.random.random() == next_draw, 'RNG consumption differs'
            counts[meta['status']] += 1
    finally:
        np.random.set_state(saved)
    return dict(cases=len(cases), exact_coordinate_equality=True,
                identical_rng_consumption=True, statuses=dict(counts),
                pixel_resampling='identity only in reference verification')


def summary(values):
    result = summarize(values)
    finite = np.asarray(values)[np.isfinite(values)]
    qs = (0, .001, .01, .025, .05, .1, .25, .5, .75, .9, .95, .975, .99, .999, 1)
    result['quantiles'] = {str(q): float(np.quantile(finite, q)) if finite.size else None for q in qs}
    return result


def max_shift(values, mode='algebraic'):
    """One signed score per image; magnitude ties use the first level."""
    if mode == 'signed-max-abs':
        indices = np.nanargmax(np.abs(values), axis=1)
        return np.take_along_axis(values, indices[:, None], axis=1)[:, 0]
    return np.nanmax(values, axis=1)


def draw_plots(before, after, output, bins, mode='algebraic'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter
    plt.rcParams.update({'font.size': 14, 'axes.titlesize': 17, 'axes.labelsize': 15,
                         'xtick.labelsize': 13, 'ytick.labelsize': 13,
                         'legend.fontsize': 13, 'axes.spines.top': False,
                         'axes.spines.right': False})
    comparisons = [(level, before[:, i], after[:, i]) for i, level in enumerate(LEVELS)]
    comparisons += [('all_levels', before.ravel(), after.ravel()),
                    ('max_shift', max_shift(before, mode), max_shift(after, mode))]
    (output / 'hist').mkdir(exist_ok=True)
    (output / 'ecdf').mkdir(exist_ok=True)
    histogram_data, cdf_data = {}, {}
    for name, b, a in comparisons:
        b, a = b[np.isfinite(b)], a[np.isfinite(a)]
        series = [('Original annotations', b, '#31688e', 'before')]
        series.append(('After V2', a, '#20854e', 'after'))
        edges = np.linspace(min(0., *(v.min() for _, v, _, _ in series)),
                            max(0., *(v.max() for _, v, _, _ in series)), bins + 1)
        low = min(np.quantile(v, .005) for _, v, _, _ in series)
        high = max(np.quantile(v, .995) for _, v, _, _ in series)
        central_edges = np.linspace(low, high, bins + 1)
        fig, axes = plt.subplots(1, 2, figsize=(18, 7.5), layout='constrained')
        cdf_fig, cdf_axes = plt.subplots(1, 2, figsize=(18, 7.5), layout='constrained')
        title = name.replace('_', ' / ')
        if name == 'max_shift' and mode == 'signed-max-abs':
            title = 'Largest-magnitude shift with original sign'
        fig.suptitle(f'{title} — before and after VertebraeShiftV2', fontsize=22)
        cdf_fig.suptitle(f'{title} — empirical CDF', fontsize=22)
        histogram_data[name + '_edges'] = edges
        histogram_data[name + '_central_edges'] = central_edges
        for label, values, color, phase in series:
            counts, _ = np.histogram(values, edges)
            density = counts / (values.size * np.diff(edges))
            central_counts, _ = np.histogram(values, central_edges)
            central_density = central_counts / (values.size * np.diff(central_edges))
            for ax, heights, boundaries in ((axes[0], central_density, central_edges),
                                            (axes[1], density, edges)):
                ax.stairs(heights, boundaries, color=color, fill=True, alpha=.12)
                ax.stairs(heights, boundaries, label=label, color=color, linewidth=2.3)
            suffix = '_' + phase
            histogram_data[name + suffix] = density
            histogram_data[name + '_central' + suffix] = central_density
            # Unique-value compression preserves the complete empirical CDF.
            x, n = np.unique(values, return_counts=True)
            y = n.cumsum() / values.size
            for ax in cdf_axes:
                ax.step(x, y, where='post', label=label, color=color, linewidth=2.3)
            prefix = name + suffix
            cdf_data[prefix + '_x'], cdf_data[prefix + '_cdf'] = x, y
        axes[0].set(xlim=(low, high), title='Central distribution (at least 99% of samples)',
                    ylabel='Probability density')
        axes[1].set(yscale='log', xlim=(edges[0], edges[-1]), title='All tails — logarithmic density',
                    ylabel='Probability density (log scale)')
        cdf_axes[0].set(xlim=(low, high), title='Central distribution (at least 99% of samples)')
        cdf_axes[1].set(xlim=(edges[0], edges[-1]), title='Complete observed range')
        for ax in cdf_axes:
            ax.set(ylim=(0, 1.01), ylabel='Cumulative probability')
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        for ax in (*axes, *cdf_axes):
            ax.set_xlabel('Signed relative shift S (+ anterior, - posterior)', labelpad=12)
            ax.axvline(0, color='grey', alpha=.5, linewidth=1)
            ax.grid(alpha=.2)
            ax.xaxis.set_major_locator(MaxNLocator(7))
            ax.legend(loc='best', framealpha=.95)
        fig.supxlabel('Density normalized over all samples; central view does not renormalize or discard tails.',
                      fontsize=12)
        fig.savefig(output / 'hist' / f'{name}.png', dpi=180)
        cdf_fig.savefig(output / 'ecdf' / f'{name}_ecdf.png', dpi=180)
        plt.close(fig)
        plt.close(cdf_fig)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / 'histograms.npz', **histogram_data)
    np.savez_compressed(CACHE / 'ecdfs.npz', **cdf_data)


def main():
    global CACHE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--experiments', type=int, default=1_000_000)
    parser.add_argument('--seed', type=int, default=21)
    parser.add_argument('--bins', type=int, default=100)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--cache-dir', type=Path, default=CACHE)
    parser.add_argument('--max-shift-mode', choices=('algebraic', 'signed-max-abs'), default='algebraic')
    args = parser.parse_args()
    CACHE = args.cache_dir.resolve()
    if args.experiments < 1 or args.bins < 1:
        parser.error('experiments and bins must be positive')
    started = time.monotonic()
    config = runpy.run_path(str(args.config))
    dataset = config['train_dataloader']['dataset']
    stages = [s for s in dataset['pipeline'] if s['type'] == 'VertebraeShiftV2']
    if len(stages) != 1:
        raise ValueError('Expected exactly one V2 in train pipeline')
    params = {k: v for k, v in stages[0].items() if k != 'type'}
    transform = VertebraeShiftV2(**params)
    annotations = ROOT / dataset['data_root'] / dataset['ann_file']
    images, audit = load_images([annotations])
    records = sorted(images.values(), key=lambda g: g['image']['id'])
    points, visibility, sizes, originals, image_ids = [], [], [], [], []
    for record in records:
        if len(record['annotations']) != 1:
            raise ValueError('Uniform image sampling requires one unambiguous instance per image')
        ann = next(iter(record['annotations'].values()))
        if ann.get('iscrowd', 0) or ann.get('num_keypoints', 0) == 0:
            raise ValueError('Unexpected annotation filtered by training loader')
        kp = np.array(ann['keypoints'], dtype=np.float32).reshape(22, 3)
        points.append(kp[:, :2])
        visibility.append(np.minimum(1, kp[:, 2]))  # MMPose CocoDataset parsing
        image = record['image']
        sizes.append((image['width'], image['height']))
        image_ids.append(image['id'])
        # Existing measurement validation and signed metric, on training float32.
        stored = dict(ann, keypoints=kp.ravel().tolist())
        row = []
        for indices in PAIR_INDICES:
            try:
                row.append(measure_pair(stored, image, indices))
            except ValueError:
                row.append(np.nan)
        originals.append(row)
    points, visibility, sizes = map(np.asarray, (points, visibility, sizes))
    originals = np.asarray(originals)
    if not np.isfinite(originals).all():
        raise ValueError('This report requires five valid baseline measurements per image')
    validation = verify(points, visibility, sizes, params, args.seed + 1000)
    print(f'Reference verification: {validation}', flush=True)
    n = args.experiments
    sample_rng = np.random.default_rng(args.seed)
    sampled = sample_rng.integers(len(records), size=n, dtype=np.int32)
    np.random.seed(args.seed)
    before = originals[sampled]
    after = before.copy()
    status = np.zeros(n, np.uint8)
    gap, sign = np.full(n, -1, np.int8), np.zeros(n, np.int8)
    ratio, fraction, delta = np.zeros(n), np.ones(n), np.zeros((n, 2))
    limited = np.zeros(n, bool)
    for experiment, index in enumerate(sampled):
        w, h = sizes[index]
        shifted, meta = slide(points[index], visibility[index], w, h, transform)
        status[experiment] = STATUSES.index(meta['status'])
        gap[experiment], sign[experiment] = meta['gap'], meta['sign']
        ratio[experiment], fraction[experiment] = meta['ratio'], meta['fraction']
        delta[experiment], limited[experiment] = meta['delta'], meta['boundary_limited']
        if meta['status'] == 'applied':
            after[experiment] = measure(shifted, np.isfinite(originals[index]))
        if (experiment + 1) % 100_000 == 0:
            print(f'{experiment + 1:,}/{n:,}; elapsed {time.monotonic() - started:.1f}s', flush=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'simulation.npz', image_index=sampled,
                        image_id=np.asarray(image_ids)[sampled], before=before, after=after,
                        before_max_shift=max_shift(before, args.max_shift_mode),
                        after_max_shift=max_shift(after, args.max_shift_mode),
                        status=status, selected_gap=gap, sign=sign, sampled_ratio=ratio,
                        boundary_fraction=fraction, boundary_limited=limited, delta_xy=delta)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / 'train_baseline.npz', image_id=image_ids,
                        keypoints=points, visibility=visibility, image_size_wh=sizes, shifts=originals)
    fields = list(LEVELS) + ['all_levels', 'max_shift']
    distributions = {}
    for phase, values in (('before', before), ('after', after), ('train_baseline', originals)):
        distributions[phase] = {name: summary(values[:, i] if i < 5 else
                                             values.ravel() if i == 5 else max_shift(values, args.max_shift_mode))
                                for i, name in enumerate(fields)}
    applied = status == STATUSES.index('applied')
    selected = gap >= 0
    diff = np.abs(after - before)
    unselected = applied[:, None] & (np.arange(5)[None] != gap[:, None])
    # float32 rigid translation can produce tiny metric changes even at other gaps.
    tolerance = 1e-6
    changed = (diff > tolerance) & unselected
    counts = {name: int((status == i).sum()) for i, name in enumerate(STATUSES)}
    def rate(count, denominator):
        return dict(count=int(count), denominator=int(denominator),
                    frequency=float(count / denominator) if denominator else None)
    telemetry = dict(status_counts=counts, status_frequencies={k: v / n for k, v in counts.items()},
                     skipped=rate(n - applied.sum(), n), applied=rate(applied.sum(), n),
                     boundary_limited_all=rate(limited.sum(), n),
                     boundary_limited_selected=rate(limited.sum(), selected.sum()),
                     boundary_limited_applied=rate((limited & applied).sum(), applied.sum()),
                     gap_counts={level: int((gap == i).sum()) for i, level in enumerate(LEVELS)},
                     positive_draws=int((sign > 0).sum()), negative_draws=int((sign < 0).sum()),
                     unselected_level_change_tolerance=tolerance,
                     unselected_changed_experiments=rate(changed.any(axis=1).sum(), applied.sum()),
                     unselected_changed_measurements=rate(changed.sum(), unselected.sum()),
                     unselected_exact_inequality=rate(((diff > 0) & unselected).sum(), unselected.sum()),
                     unselected_max_abs_change=float(diff[unselected].max()) if unselected.any() else None,
                     unselected_change_by_level={level: rate(changed[:, i].sum(), unselected[:, i].sum())
                                                for i, level in enumerate(LEVELS)})
    source_paths = [args.config, annotations, Path(__file__),
                    ROOT / 'augmentations/vertebrae_shift_v2.py',
                    ROOT / 'tools/analyze_vertebrae_shifts.py']
    stats = dict(seed=args.seed, experiments=n, train_images=len(records), params=params,
                 config=str(args.config), input_audit=audit, reference_verification=validation,
                 distributions=distributions, telemetry=telemetry,
                 max_shift_mode=args.max_shift_mode, cache_dir=str(CACHE), bins=args.bins,
                 definition='S=dot(B-P,(B-A)/|B-A|)/|B-A|; max_shift=' + (
                     'S[argmax(abs(S))], original sign, first level breaks magnitude ties'
                     if args.max_shift_mode == 'signed-max-abs' else 'max(S1,...,S5), signed'),
                 sampling='Uniform train images with replacement, original labels every trial; V2 only',
                 baseline='Paired original float32 training labels for each sampled image; full train baseline also saved',
                 rng='Image sampling: NumPy Generator/PCG64(seed); V2: NumPy RandomState/MT19937(seed), independent streams',
                 status_codes=dict(enumerate(STATUSES)), selected_gap_codes=dict(enumerate(LEVELS)),
                 std_ddof=0, quantile_method='linear', histogram_normalization='density, area=1',
                 versions=dict(python=platform.python_version(), numpy=np.__version__),
                 sha256={str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p):
                         hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths})
    draw_plots(before, after, output, args.bins, args.max_shift_mode)
    stats['elapsed_seconds'] = time.monotonic() - started
    (output / 'statistics.json').write_text(json.dumps(stats, indent=2, allow_nan=False) + '\n')
    with (output / 'statistics.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['phase', 'measurement', 'count', 'mean', 'std', 'min', 'max', 'q01', 'q05', 'q50', 'q95', 'q99'])
        for phase, values in distributions.items():
            for name, s in values.items():
                writer.writerow([phase, name, s['valid_count'], s['mean'], s['std'], s['minimum'], s['maximum'],
                                 *[s['quantiles'][str(q)] for q in (.01, .05, .5, .95, .99)]])
    print(json.dumps(telemetry, indent=2))
    print(f'Saved to {output}; elapsed {stats["elapsed_seconds"]:.1f}s')


if __name__ == '__main__':
    main()
