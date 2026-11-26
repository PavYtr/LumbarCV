#!/usr/bin/env python3
"""Split BUU using signed largest-magnitude shifts: 5% per tail to test."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.analyze_signed_max_abs_shifts import load_buu_landmarks, select_signed_max_abs
from tools.analyze_vertebrae_shifts import analyze, load_images, summarize
from tools.split_buu_by_max_shift import coco_split, plot_splits, split_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'BUU-LSPINE_2000')
    parser.add_argument('--annotations', type=Path, default=ROOT / 'data/LumbarCoco2000/annotations')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/LumbarCoco2000SignedMaxAbsShiftTails')
    parser.add_argument('--report-dir', type=Path,
                        default=ROOT / 'reports/buu_vertebrae_shift/signed_max_abs_tail_split')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    # Recompute the metric from original CSVs; preserve existing COCO records.
    originals, source_audit = load_buu_landmarks(args.source)
    rows, issues = analyze(originals)
    if issues:
        parser.error(f'{len(issues)} invalid original measurements')
    for row in rows:
        row['max_shift'], row['max_shift_level'] = select_signed_max_abs(row)
    splits, ranked, lower, upper = split_rows(rows, args.seed)
    if lower[-1]['max_shift'] >= 0 or upper[0]['max_shift'] <= 0:
        parser.error('not enough strictly negative/positive images for two 5% tails')
    paths = sorted(args.annotations.resolve().glob('*.json'))
    if not paths:
        parser.error('no source COCO annotations found')
    groups, coco_audit = load_images(paths)
    if set(groups) != set(originals):
        parser.error('original CSV and COCO image sets differ')
    for name, group in groups.items():
        if group['image'] != originals[name]['image']:
            # Additional COCO fields are allowed, but identity and dimensions must agree.
            if any(group['image'].get(k) != originals[name]['image'][k]
                   for k in ('id', 'file_name', 'width', 'height')):
                parser.error(f'original CSV/COCO metadata mismatch: {name}')
    template = json.loads(paths[0].read_text())
    if any(json.loads(path.read_text())['categories'] != template['categories'] for path in paths):
        parser.error('source COCO categories differ')

    output, report = args.output.resolve(), args.report_dir.resolve()
    source_images = (args.source / 'LA').resolve()
    if output.exists() or report.exists():
        parser.error('refusing to overwrite existing output or report directory')
    if output == report or output in report.parents or report in output.parents:
        parser.error('output and report must be separate directories')
    for destination in (output, report):
        if destination == source_images or source_images in destination.parents:
            parser.error('outputs must be outside the source image directory')

    members = {name: {r['image_id'] for r in entries} for name, entries in splits.items()}
    assert set.union(*members.values()) == {r['image_id'] for r in rows}
    assert sum(map(len, members.values())) == len(rows)
    output_documents = {}
    for name, entries in splits.items():
        document = coco_split(template, groups, entries, name)
        document['info']['split_scheme'] = 'signed_max_abs_shift_rank_tails_5_percent_each'
        document['info']['shift_metric'] = 'S[argmax(abs(S))], preserving sign; original BUU CSV'
        output_documents[name] = document

    # Verify record preservation before writing anything.
    images = {im['id']: im for group in groups.values() for im in [group['image']]}
    for document in output_documents.values():
        assert document['categories'] == template['categories']
        for im in document['images']:
            assert im == images[im['id']]
        for annotation in document['annotations']:
            group = groups[images[annotation['image_id']]['file_name']]
            assert annotation in group['annotations'].values()

    (output / 'annotations').mkdir(parents=True)
    (output / 'images').symlink_to(source_images, target_is_directory=True)
    report.mkdir(parents=True)
    hashes = {}
    for name, document in output_documents.items():
        raw = (json.dumps(document, indent=2, allow_nan=False) + '\n').encode()
        (output / 'annotations' / f'lumbar_keypoints_{name}.json').write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()

    assignment = {r['image_id']: name for name, entries in splits.items() for r in entries}
    low_ids, high_ids = ({r['image_id'] for r in tail} for tail in (lower, upper))
    with (report / 'split_manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        fields = ['rank', *ranked[0], 'split', 'selection']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for rank, row in enumerate(ranked, 1):
            ident = row['image_id']
            selection = 'negative_tail' if ident in low_ids else 'positive_tail' if ident in high_ids else 'middle'
            writer.writerow(dict(row, rank=rank, split=assignment[ident], selection=selection))
    for audit in (source_audit, coco_audit):
        for source in audit['sources']:
            if hashlib.sha256(Path(source['path']).read_bytes()).hexdigest() != source['sha256']:
                raise RuntimeError('source changed during split creation')
    stats = dict(
        dataset=str(output), seed=args.seed, processed_images=len(rows),
        metric='S[argmax(abs(S))] over five levels, preserving original sign; recomputed from BUU CSV',
        selection='Sort by (max_shift, image_id, image_name); lowest/highest 5% to test; '
                  'shuffle remaining 90% with random.Random(seed), split train:val=8:1',
        counts={name: len(entries) for name, entries in splits.items()},
        images_per_tail=len(lower),
        boundaries=dict(negative_test_max=lower[-1]['max_shift'], positive_test_min=upper[0]['max_shift']),
        statistics={name: summarize([r['max_shift'] for r in entries]) for name, entries in splits.items()},
        original_csv_audit=source_audit, coco_audit=coco_audit,
        output_annotations_sha256=hashes,
        validation=dict(complete_coverage=True, disjoint_splits=True, original_records_preserved=True,
                        strictly_negative_lower_tail=True, strictly_positive_upper_tail=True,
                        source_hashes_unchanged=True))
    (report / 'split_statistics.json').write_text(json.dumps(stats, indent=2, allow_nan=False) + '\n')
    plot_splits(splits, lower, upper, report, metric_label='Signed largest-magnitude shift')
    print(json.dumps({k: stats[k] for k in ('dataset', 'counts', 'images_per_tail', 'boundaries')}, indent=2))


if __name__ == '__main__':
    main()
