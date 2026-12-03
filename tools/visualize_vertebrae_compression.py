#!/usr/bin/env python3
"""Inspect compression on five real train samples without editing train configs.

Reuses render_panel from visualize_augmentation.py. Seeds deliberately cover
L1--L5 and both directions; source images are sampled from train only. A JSON
manifest records rejected candidates and the exact seeds and coefficients.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from mmcv.transforms import Compose
from mmengine.config import Config
from mmpose.registry import DATASETS
from mmpose.utils import register_all_modules

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from augmentations.vertebrae_compression import VertebraeCompression
from tools.visualize_augmentation import render_panel


def seed_for(level, anterior, start):
    # Match the transform's actual RNG calls rather than forcing its choice.
    seed = start
    while True:
        rng = np.random.RandomState(seed)
        rng.random()
        if rng.randint(5) == level and (rng.random() < .8) == anterior:
            return seed
        seed += 1


def geometry_panel(sample, title, field, original, show_vectors=False):
    """Overlay the fixed local frame and unscaled global displacement arrows."""
    panel = render_panel(sample, title, False)
    image = panel[46:]  # render_panel's header is separate from image coordinates.
    origin = field.origin
    length = .65 * (field.right - field.left)
    thickness = max(2, round(image.shape[0] / 800))
    text_scale = max(.5, image.shape[0] / 1800)
    start = tuple(np.rint(origin).astype(int))
    for axis, color, label in ((field.basis[0], (255, 190, 0), '+X local'),
                               (field.basis[1], (255, 80, 40), '+Y compression')):
        end = tuple(np.rint(origin + length * axis).astype(int))
        cv2.arrowedLine(image, start, end, color, thickness, cv2.LINE_AA, tipLength=.12)
        cv2.putText(image, label, end, cv2.FONT_HERSHEY_SIMPLEX, text_scale,
                    color, thickness, cv2.LINE_AA)
    cv2.circle(image, start, thickness + 2, (255, 255, 255), -1, cv2.LINE_AA)
    if show_vectors:
        current = sample['keypoints'][0, :, :2]
        for before, after in zip(original[:, :2], current):
            if np.isfinite([before, after]).all() and np.linalg.norm(after-before) > 1e-4:
                a, b = tuple(np.rint(before).astype(int)), tuple(np.rint(after).astype(int))
                cv2.circle(image, a, thickness + 3, (220, 40, 255), thickness, cv2.LINE_AA)
                cv2.arrowedLine(image, a, b, (220, 40, 255), thickness,
                                cv2.LINE_AA, tipLength=.22)
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/rtmpose-m_lumbar-coco2000_fullimage.py')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'output/visualizations/vertebrae_compression')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    register_all_modules()
    config = Config.fromfile(str(args.config))
    dataset_config = copy.deepcopy(config.train_dataloader.dataset)
    dataset_config.pipeline = []
    dataset = DATASETS.build(dataset_config)
    load = Compose([dict(type='LoadImage')])
    transform = VertebraeCompression()
    order = np.random.default_rng(args.seed).permutation(len(dataset))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    previous_manifest = args.output_dir / 'manifest.json'
    previous_files = []
    if previous_manifest.exists():
        for record in json.loads(previous_manifest.read_text())['samples']:
            previous_files.extend(record[key] for key in ('output', 'detail_output') if key in record)
    records, rejected, thumbnails = [], [], []
    position = 0
    for level in range(5):
        anterior = level != 1  # Include a posterior example, retaining p=.8.
        seed = seed_for(level, anterior, args.seed + 100 * level)
        while position < len(order):
            index = int(order[position])
            position += 1
            data = load(copy.deepcopy(dataset.get_data_info(index)))
            before = copy.deepcopy(data)
            np.random.seed(seed)
            after = transform(data)
            if np.array_equal(before['keypoints'], after['keypoints']):
                rejected.append(dict(index=index, level=f'L{level + 1}', seed=seed))
                continue
            break
        else:
            raise RuntimeError(f'No valid training sample for L{level + 1}')
        points = before['keypoints'][0]
        field = transform._geometry(points, before['keypoints_visible'][0], level, before['img'].shape)
        local_after = field.to_local(after['keypoints'][0, :, :2])
        local_before = field.to_local(points[:, :2])
        delta = (local_after[4*level:4*level+2, 1] -
                 local_before[4*level:4*level+2, 1])
        height = field.line(field.bottom, field.top[:, 0]) - field.top[:, 1]
        field.displacements = delta.astype(float)
        ratios = delta / height
        filename = f'{level + 1:02d}_L{level + 1}_{Path(data["img_path"]).stem}.jpg'
        for panel in (before, after):
            panel['transformed_keypoints'] = panel['keypoints'][..., :2]
        direction = 'anterior' if anterior else 'posterior'
        before_panel = geometry_panel(before, 'Before: local axes', field, points)
        after_panel = geometry_panel(after, f'L{level + 1} {direction}: displacement vectors',
                                     field, points, show_vectors=True)
        comparison = np.hstack((before_panel, after_panel))
        # Keep the annotated original-resolution view and a compact overview.
        if not cv2.imwrite(str(args.output_dir / filename), comparison):
            raise OSError(filename)
        # A close view makes both the x component and the stationary lower
        # plate visible at normal viewing size, with the same unscaled arrows.
        support = field.support_polygon()
        padding = .9 * (field.right - field.left)
        low = np.maximum(0, np.floor(support.min(axis=0) - padding)).astype(int)
        high = np.minimum([data['img'].shape[1], data['img'].shape[0]],
                          np.ceil(support.max(axis=0) + padding)).astype(int)
        left, top = low
        right, bottom = high
        detail = np.hstack((before_panel[top+46:bottom+46, left:right],
                            after_panel[top+46:bottom+46, left:right]))
        detail_name = f'{Path(filename).stem}_detail.jpg'
        if not cv2.imwrite(str(args.output_dir / detail_name), detail):
            raise OSError(detail_name)
        thumbnail_height = round(comparison.shape[0] * 640 / comparison.shape[1])
        thumbnail = cv2.resize(comparison, (640, thumbnail_height), interpolation=cv2.INTER_AREA)
        thumbnails.append(thumbnail)
        # Actual pipeline integration: same pixels/points through crop/affine
        # and SimCC target generation, without a model or training run.
        check = Compose([dict(type='FullImageBBox'),
                         dict(type='GetBBoxCenterScale', padding=1.0),
                         dict(type='TopdownAffine', input_size=(256, 512)),
                         dict(type='GenerateTarget', encoder=config.codec),
                         dict(type='PackPoseInputs')])(copy.deepcopy(after))
        if not np.isfinite(check['inputs'].numpy()).all():
            raise RuntimeError('Non-finite packed training inputs')
        labels = check['data_samples'].gt_instance_labels
        if (not (labels.keypoint_weights > 0).all() or
                not (labels.keypoint_x_labels.sum(axis=-1) > 0).all() or
                not (labels.keypoint_y_labels.sum(axis=-1) > 0).all()):
            raise RuntimeError('Compression lost a labelled SimCC target')
        record = dict(index=index, image_id=int(data['img_id']), image_path=data['img_path'],
                      level=f'L{level + 1}', direction=direction, seed=seed,
                      anterior_compression=float(ratios[0]), posterior_compression=float(ratios[1]),
                      image_shape=list(before['img'].shape), output=filename, detail_output=detail_name,
                      pipeline_check='FullImageBBox -> GetBBoxCenterScale -> TopdownAffine -> GenerateTarget -> PackPoseInputs',
                      positive_target_weights=int((labels.keypoint_weights > 0).sum()),
                      max_other_keypoint_displacement=float(np.max(np.abs(
                          np.delete(after['keypoints'][0] - points, [4*level, 4*level+1], axis=0)))),
                      local_frame=dict(origin_global_xy=field.origin.tolist(),
                                       axis_x_global_xy=field.basis[0].tolist(),
                                       axis_y_global_xy=field.basis[1].tolist()),
                      top_displacements_global_xy=(after['keypoints'][0, 4*level:4*level+2, :2] -
                                                   points[4*level:4*level+2, :2]).tolist(),
                      source_boundaries_local=dict(upper=field.upper.tolist(), top=field.top.tolist(),
                                                   bottom=field.bottom.tolist()),
                      horizontal_support_local=[field.left - field.margin, field.right + field.margin])
        records.append(record)
        print(f'{filename}: seed={seed}, F={ratios[0]:.4f}, B={ratios[1]:.4f}')
    cv2.imwrite(str(args.output_dir / 'overview.jpg'), np.vstack(thumbnails))
    manifest = dict(geometry='lower_endplate_local_frame',
                    overlay_legend=dict(local_x='cyan', local_y='blue',
                                        displacement_vectors='magenta, true scale'),
                    config=str(args.config), train_annotation=dataset.ann_file,
                    selection_seed=args.seed, selection='One valid image per L1-L5; seeds selected for level and direction, images in seeded random order',
                    parameters={name: getattr(transform, name) for name in (
                        'p', 'compression_range', 'opposite_compression_ratio_range',
                        'anterior_probability', 'lateral_margin_ratio', 'min_height_ratio', 'max_attempts')},
                    rejected_candidates=rejected, samples=records)
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    # Remove only obsolete artifacts explicitly recorded by this script's
    # previous successful run; leave unrelated user files untouched.
    current_files = {record[key] for record in records for key in ('output', 'detail_output')}
    for filename in set(previous_files) - current_files:
        path = args.output_dir / filename
        if path.parent == args.output_dir and path.is_file():
            path.unlink()


if __name__ == '__main__':
    main()
