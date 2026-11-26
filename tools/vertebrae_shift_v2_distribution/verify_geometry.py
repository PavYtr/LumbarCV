#!/usr/bin/env python3
"""Verify all train cuts, preservation of plate lengths and nonselected shifts."""
import csv
import argparse
import json
from unittest.mock import patch
import numpy as np
import simulate as sim
from augmentations.vertebrae_crop import KEYPOINT_NAMES


def load(path):
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=sim.Path, default=sim.DEFAULT_OUTPUT)
    args = parser.parse_args()
    HERE = args.output_dir.resolve()
    new_stats = json.loads((HERE/'statistics.json').read_text())
    sim.CACHE = sim.Path(new_stats.get('cache_dir', sim.CACHE))
    fixed = load(HERE/'simulation.npz')
    train = load(sim.CACHE/'train_baseline.npz')
    # Every possible cut is checked, independently of its chance of appearing in MC.
    transform = sim.VertebraeShiftV2(**new_stats['params'])
    exhaustive = []
    kappas = np.empty((len(train['keypoints']),5))
    for index, points in enumerate(train['keypoints']):
        for gap in range(5):
            origin,tangent,normal = transform._cut(points,train['visibility'][index],gap)
            moving = (points.astype(float)-origin)@normal < 0
            _,a,b = sim.PAIR_INDICES[gap]
            lower = points[b].astype(float)-points[a]
            kappas[index,gap] = tangent@lower/(lower@lower)
            bad = bool(np.any((moving != sim.EXPECTED_MOVING_MASKS[gap]) & (train['visibility'][index]>0)))
            with patch('numpy.random.random',return_value=0.), \
                    patch('numpy.random.randint',side_effect=[gap,1]), \
                    patch('numpy.random.uniform',return_value=.1):
                shifted,meta = sim.slide(points,train['visibility'][index],*train['image_size_wh'][index],transform)
            assert (meta['status']=='anatomy_skip') == bad
            if bad:
                np.testing.assert_array_equal(shifted,points)
            exhaustive.append(dict(image_id=int(train['image_id'][index]),gap=sim.LEVELS[gap],
                                   anatomy_mismatch=bad,status=meta['status']))
    with (sim.CACHE/'all_cuts.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(exhaustive[0]));writer.writeheader();writer.writerows(exhaustive)
    # Reconstruct stored float32 landmarks, not just their ideal float64 translation.
    plate_names=list(dict.fromkeys(name[:-1] for name in KEYPOINT_NAMES))
    plate_indices=np.array([[KEYPOINT_NAMES.index(name+'F'),KEYPOINT_NAMES.index(name+'B')]
                            for name in plate_names])
    applied=np.flatnonzero(fixed['status']==sim.STATUSES.index('applied'))
    length_max_abs=np.zeros(len(plate_names));length_max_relative=np.zeros(len(plate_names))
    plate_violations=np.zeros(len(plate_names),np.int64)
    formula_max=0.;metric_max=0.
    for start in range(0,len(applied),10_000):
        trials=applied[start:start+10_000]
        points=train['keypoints'][fixed['image_index'][trials]]
        shifted=points.copy()
        masks=sim.EXPECTED_MOVING_MASKS[fixed['selected_gap'][trials]]
        deltas=np.broadcast_to(fixed['delta_xy'][trials,None,:],points.shape)
        shifted[masks] += deltas[masks]
        before_lengths=np.linalg.norm(points[:,plate_indices[:,1]].astype(float)-points[:,plate_indices[:,0]],axis=-1)
        after_lengths=np.linalg.norm(shifted[:,plate_indices[:,1]].astype(float)-shifted[:,plate_indices[:,0]],axis=-1)
        error=np.abs(after_lengths-before_lengths)
        relative=error/before_lengths
        length_max_abs=np.maximum(length_max_abs,error.max(axis=0))
        length_max_relative=np.maximum(length_max_relative,relative.max(axis=0))
        plate_violations+=(error>1e-3).sum(axis=0)
        for gap,(p,a,b) in enumerate(sim.PAIR_INDICES):
            lower=shifted[:,b].astype(float)-shifted[:,a]
            diff=shifted[:,b].astype(float)-shifted[:,p]
            metric=np.einsum('ij,ij->i',diff,lower)/np.einsum('ij,ij->i',lower,lower)
            metric_max=max(metric_max,float(np.abs(metric-fixed['after'][trials,gap]).max()))
        g=fixed['selected_gap'][trials]
        kappa=kappas[fixed['image_index'][trials],g]
        ideal=fixed['before'][trials,g]+fixed['sign'][trials]*fixed['sampled_ratio'][trials]*fixed['boundary_fraction'][trials]*kappa
        formula_max=max(formula_max,float(np.abs(ideal-fixed['after'][trials,g]).max()))
    diff=np.abs(fixed['after']-fixed['before'])
    moving=fixed['status']==sim.STATUSES.index('applied')
    unselected=moving[:,None] & (np.arange(5)[None] != fixed['selected_gap'][:,None])
    significant=(diff>1e-6)&unselected
    assert not significant.any()
    assert not plate_violations.any()
    assert length_max_relative.max()<2e-6
    assert formula_max<1e-6
    assert metric_max<1e-14
    result=dict(experiments=len(fixed['status']), seed=new_stats['seed'],
                params=new_stats['params'],
                exhaustive_combinations=len(exhaustive),
                rejected_combinations=sum(row['anatomy_mismatch'] for row in exhaustive),
                rejected_images=len({row['image_id'] for row in exhaustive if row['anatomy_mismatch']}),
                plate_length_tolerance_px=1e-3,
                plate_lengths={name:dict(max_abs_change_px=float(length_max_abs[j]),
                                        max_relative_change=float(length_max_relative[j]),
                                        changes_above_tolerance=int(plate_violations[j]))
                               for j,name in enumerate(plate_names)},
                plate_length_measurements=int(len(applied)*len(plate_names)),
                nonselected_shift_tolerance=1e-6,
                nonselected_changed_events=int(significant.any(axis=1).sum()),
                nonselected_max_abs_change=float(diff[unselected].max()),
                linear_formula_max_abs_error=formula_max,
                reconstructed_metric_max_abs_error=metric_max)
    (HERE/'geometry_statistics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key!='plate_lengths'},indent=2))


if __name__=='__main__':
    main()
