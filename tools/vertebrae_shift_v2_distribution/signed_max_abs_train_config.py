"""Coordinate simulation inputs only; this is not a model training config."""

train_dataloader = dict(dataset=dict(
    data_root='data/LumbarCoco2000SignedMaxAbsShiftTails/',
    ann_file='annotations/lumbar_keypoints_train.json',
    data_prefix=dict(img='images/'),
    pipeline=[dict(type='VertebraeShiftV2', prob=0.2,
                   negative_shift_ratio_range=(0.0, 0.3),
                   positive_shift_ratio_range=(0.0, 0.35))]))
