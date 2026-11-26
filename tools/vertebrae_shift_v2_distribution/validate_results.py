#!/usr/bin/env python3
"""Validate saved artifacts and replay the first 10,000 Monte Carlo trials."""
import hashlib
import argparse
import io
import json
import csv
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=simulate.DEFAULT_OUTPUT)
    args = parser.parse_args()
    folder = args.output_dir.resolve()
    stats = json.loads((folder / 'statistics.json').read_text())
    simulate.CACHE = Path(stats.get('cache_dir', simulate.CACHE))
    # Materialize once: NPZ indexing otherwise decompresses an array on every access.
    with np.load(folder / 'simulation.npz') as archive:
        data = {key: archive[key] for key in archive.files}
    with np.load(simulate.CACHE / 'train_baseline.npz') as archive:
        train = {key: archive[key] for key in archive.files}
    n = stats['experiments']
    assert data['before'].shape == data['after'].shape == (n, 5)
    assert np.isfinite(data['before']).all() and np.isfinite(data['after']).all()
    np.testing.assert_array_equal(data['before'], train['shifts'][data['image_index']])
    mode = stats.get('max_shift_mode', 'algebraic')
    for phase in ('before', 'after'):
        values = data[phase]
        if mode == 'signed-max-abs':
            expected = values[np.arange(n), np.abs(values).argmax(axis=1)]
        else:
            expected = values.max(axis=1)
        np.testing.assert_array_equal(data[phase + '_max_shift'], expected)
    for source, expected in stats['sha256'].items():
        assert hashlib.sha256((simulate.ROOT / source).read_bytes()).hexdigest() == expected, source
    source = Path(stats['input_audit']['sources'][0]['path'])
    annotations = json.loads(source.read_text())
    config = simulate.runpy.run_path(stats['config'])
    dataset = config['train_dataloader']['dataset']
    for record in annotations['images']:
        path = simulate.ROOT / dataset['data_root'] / dataset['data_prefix']['img'] / record['file_name']
        with Image.open(path) as image:
            assert image.size == (record['width'], record['height']), str(path)
    # Reproduce sampling independently, then consume V2 draws in their original order.
    sampled = np.random.default_rng(stats['seed']).integers(
        stats['train_images'], size=n, dtype=np.int32)
    np.testing.assert_array_equal(sampled, data['image_index'])
    np.random.seed(stats['seed'])
    transform = simulate.VertebraeShiftV2(**stats['params'])
    count = min(10_000, n)
    for trial, index in enumerate(sampled[:count]):
        w, h = train['image_size_wh'][index]
        shifted, meta = simulate.slide(train['keypoints'][index], train['visibility'][index], w, h, transform)
        for key, value in (('status', simulate.STATUSES.index(meta['status'])),
                           ('selected_gap', meta['gap']), ('sign', meta['sign']),
                           ('sampled_ratio', meta['ratio']), ('boundary_fraction', meta['fraction']),
                           ('boundary_limited', meta['boundary_limited']), ('delta_xy', meta['delta'])):
            np.testing.assert_array_equal(value, data[key][trial])
        np.testing.assert_array_equal(simulate.measure(shifted, [True] * 5), data['after'][trial])
    # Replay rare observed outcomes through the ORIGINAL coordinate path as well.
    applied = data['status'] == simulate.STATUSES.index('applied')
    np.testing.assert_array_equal(data['before'][~applied], data['after'][~applied])
    for sign, key in ((-1, 'negative_shift_ratio_range'), (1, 'positive_shift_ratio_range')):
        drawn = data['sampled_ratio'][data['sign'] == sign]
        low, high = stats['params'][key]
        assert np.all((drawn >= low) & (drawn <= high))
    unselected = applied[:, None] & (np.arange(5)[None] != data['selected_gap'][:, None])
    changed = ((np.abs(data['after'] - data['before']) > 1e-6) & unselected).any(axis=1)
    rare = np.flatnonzero(data['boundary_limited'] | changed |
                         (data['status'] == simulate.STATUSES.index('anatomy_skip')))
    for trial in rare:
        index = sampled[trial]
        w, h = train['image_size_wh'][index]
        data_in = dict(img=np.broadcast_to(np.uint8(0), (int(h), int(w))),
                       keypoints=train['keypoints'][index][None].copy(),
                       keypoints_visible=train['visibility'][index][None].copy())
        with patch('numpy.random.random', return_value=0.), \
                patch('numpy.random.randint', side_effect=[int(data['selected_gap'][trial]), int(data['sign'][trial] > 0)]), \
                patch('numpy.random.uniform', return_value=float(data['sampled_ratio'][trial])), \
                patch.object(transform, '_slide_image', side_effect=lambda image, upper, delta: image):
            expected = transform.transform(data_in)['keypoints'][0]
        np.testing.assert_array_equal(simulate.measure(expected, [True] * 5), data['after'][trial])
    with (simulate.CACHE / 'unselected_level_changes.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['trial_zero_based', 'image_id', 'selected_gap', 'changed_level',
                         'before', 'after', 'difference', 'selected_ratio', 'delta_x', 'delta_y'])
        changes = (np.abs(data['after'] - data['before']) > 1e-6) & unselected
        for trial, level in zip(*np.nonzero(changes)):
            writer.writerow([trial, data['image_id'][trial], simulate.LEVELS[data['selected_gap'][trial]],
                             simulate.LEVELS[level], data['before'][trial, level], data['after'][trial, level],
                             data['after'][trial, level] - data['before'][trial, level],
                             data['sampled_ratio'][trial], *data['delta_xy'][trial]])
    hist = np.load(simulate.CACHE / 'histograms.npz')
    cdfs = np.load(simulate.CACHE / 'ecdfs.npz')
    for name in (*simulate.LEVELS, 'all_levels', 'max_shift'):
        for phase in ('before', 'after'):
            density = hist[f'{name}_{phase}']
            assert np.isclose(np.sum(density * np.diff(hist[f'{name}_edges'])), 1.)
            x, y = cdfs[f'{name}_{phase}_x'], cdfs[f'{name}_{phase}_cdf']
            assert np.all(np.diff(x) > 0) and np.all(np.diff(y) > 0) and y[-1] == 1.
            assert (folder / 'hist' / f'{name}.png').stat().st_size > 0
            assert (folder / 'ecdf' / f'{name}_ecdf.png').stat().st_size > 0
    suite = unittest.TestSuite()
    for pattern in ('test_vertebrae_shift_v2.py', 'test_analyze_vertebrae_shifts.py'):
        suite.addTests(unittest.defaultTestLoader.discover(str(simulate.ROOT / 'tests'), pattern=pattern))
    log = io.StringIO()
    tests = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    (simulate.CACHE / 'unit_tests.txt').write_text(log.getvalue())
    assert tests.wasSuccessful(), log.getvalue()
    result = dict(passed=True, experiments=n, replayed_trials=count,
                  replay_exact=True, image_header_sizes_verified=len(annotations['images']),
                  source_hashes_verified=True, histogram_integrals_verified=True,
                  ecdf_monotonicity_verified=True, existing_unit_tests_passed=tests.testsRun,
                  rare_cases_verified_against_original=len(rare))
    (simulate.CACHE / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
    write_report(folder, stats, result)
    print(json.dumps(result, indent=2))


def write_report(folder, stats, validation):
    t = stats['telemetry']
    before = stats['distributions']['before']['max_shift']
    after = stats['distributions']['after']['max_shift']
    lines = [
        '# Распределение межпозвонковых смещений после VertebraeShiftV2',
        '',
        f'На train из {stats["train_images"]} снимков V2 применена в '
        f'{100*t["applied"]["frequency"]:.4f}% опытов. '
        f'Диапазон max_shift до аугментации: от {before["minimum"]:.6f} до {before["maximum"]:.6f}; '
        f'после: от {after["minimum"]:.6f} до {after["maximum"]:.6f}.',
        '',
        '## Методика',
        '',
        f'Экспериментов: {stats["experiments"]:,}; снимков train: {stats["train_images"]}; seed={stats["seed"]}.',
        'Равновероятная выборка снимков с возвращением. Каждый опыт начинается с исходной разметки.',
        'Использована только V2, без grid distortion, crop, affine и других аугментаций.',
        '',
        f'Конфиг: [{Path(stats["config"]).name}](../../../{Path(stats["config"]).resolve().relative_to(simulate.ROOT)}).',
        '',
        'Параметры V2:',
        '',
        '```json',
        json.dumps(stats['params'], indent=2),
        '```',
        '',
        'Метрика из [tools/analyze_vertebrae_shifts.py](../../../tools/analyze_vertebrae_shifts.py): '
        '`S = dot(B-P, u) / |B-A|`, где `u = (B-A) / |B-A|`.',
        'Положительный знак — переднее смещение. ' + (
            '`max_shift = S[argmax(abs(S))]` — максимум по модулю с сохранением знака; '
            'при равных модулях выбирается первый уровень.'
            if stats.get('max_shift_mode') == 'signed-max-abs' else
            '`max_shift` — алгебраический максимум пяти S.'),
        'Диапазоны V2 задают величину добавляемого переноса относительно длины разреза, '
        'а не границы итогового S. Направление выбирается равновероятно.',
        'Координаты `float32` и видимость `min(1, v)` соответствуют парсеру MMPose CocoDataset.',
        'Метрика допускает только исходные точки с COCO `v=2`; в train все пять измерений валидны.',
        'Для графиков «до» используются те же выбранные снимки, что и «после».',
        f'Отдельно сохранена полная исходная выборка из {stats["train_images"]} снимков без Монте-Карло весов.',
        f'Аннотации train: `{stats["input_audit"]["sources"][0]["path"]}`.',
        '',
        '## Применение, пропуски и ограничения границами',
        '',
        f'Применение: {t["applied"]["count"]:,} ({100*t["applied"]["frequency"]:.4f}% всех опытов).',
        f'Пропуски: {t["skipped"]["count"]:,} ({100*t["skipped"]["frequency"]:.4f}%).',
        '',
        '| Результат | Число экспериментов |',
        '| --- | ---: |',
        *[f'| `{name}` | {count:,} |' for name, count in t['status_counts'].items()],
        '',
        f'Ограничение границами: {t["boundary_limited_all"]["count"]} '
        f'({100*t["boundary_limited_all"]["frequency"]:.4f}% всех опытов; '
        f'{100*t["boundary_limited_selected"]["frequency"]:.6f}% с выбранным промежутком).',
        f'Из {t["boundary_limited_all"]["count"]} ограниченных переносов '
        f'{t["boundary_limited_applied"]["count"]} применены; '
        f'{t["status_counts"]["invalid_stored"]} пропущены финальной проверкой float32.',
        'Это поведение исходной V2: финальная проверка после переноса и записи float32',
        'отвергает координаты за границами, в том числе из-за погрешностей вычислений.',
        '',
        '## Изменения невыбранных уровней',
        '',
        f'Изменение невыбранного уровня `|ΔS| > {t["unselected_level_change_tolerance"]}`: '
        f'{t["unselected_changed_experiments"]["count"]} опытов '
        f'({100*t["unselected_changed_experiments"]["frequency"]:.6f}% применённых; '
        f'{100*t["unselected_changed_experiments"]["count"]/stats["experiments"]:.6f}% всех).',
        f'Максимальное |ΔS| невыбранного уровня: {t["unselected_max_abs_change"]:.9f}.',
        '',
        '| Уровень | Число изменений выше допуска |',
        '| --- | ---: |',
        *[f'| {level} | {value["count"]} |' for level, value in t['unselected_change_by_level'].items()],
        '',
        'V2 выбирает движущиеся точки по геометрической полуплоскости и проверяет её совпадение',
        'с ожидаемой анатомической маской на всех размеченных точках. Несовпадение означает пропуск',
        'без повторного выбора промежутка. Проверка предотвращает разделение позвонков по размеченным точкам.',
        'Редкие случаи сверены с реализацией V2.',
        f'При точном сравнении без допуска изменены {t["unselected_exact_inequality"]["count"]:,} '
        'невыбранных измерений: это включает малые погрешности float32 при общем переносе.',
        '',
        '## Сводка распределений',
        '',
        'Стандартное отклонение рассчитано с `ddof=0`, квантили — методом `linear`.',
        '',
        '| Измерение | Фаза | Среднее | Std | Q01 | Q50 | Q99 | Min | Max |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name in (*simulate.LEVELS, 'all_levels', 'max_shift'):
        for phase in ('before', 'after'):
            s = stats['distributions'][phase][name]
            values = [s['mean'], s['std'], s['quantiles']['0.01'], s['quantiles']['0.5'],
                      s['quantiles']['0.99'], s['minimum'], s['maximum']]
            phase_label = 'До V2' if phase == 'before' else 'После V2'
            lines.append(f'| {name} | {phase_label} | ' + ' | '.join(f'{value:.6f}' for value in values) + ' |')
    lines += [
        '',
        '## Графики',
        '',
        'Гистограммы и ECDF сохранены отдельно. Для каждого распределения доступны центральный '
        'интервал и полный диапазон. PDF не создаются.',
        '',
        '| Измерение | Гистограмма | ECDF |',
        '| --- | --- | --- |',
        *[f'| {name} | [PNG]({"hist/" if (folder / "hist").is_dir() else ""}{name}.png) '
          f'| [PNG]({"ecdf/" if (folder / "ecdf").is_dir() else ""}{name}_ecdf.png) |'
          for name in (*simulate.LEVELS, 'all_levels', 'max_shift')],
        '',
        '## Проверки',
        '',
        f'- {stats["reference_verification"]["cases"]} реальных и искусственных случаев: '
        'координаты совпали точно, расход RNG совпал.',
        f'- Первые {validation["replayed_trials"]:,} опытов воспроизведены точно из seed.',
        f'- {validation["rare_cases_verified_against_original"]} наблюдаемых редких случаев '
        '(границы / невыбранные уровни) сверены с оригинальной V2.',
        f'- Размеры {validation["image_header_sizes_verified"]} снимков сверены по заголовкам файлов без декодирования пикселей.',
        f'- Существующие тесты: {validation["existing_unit_tests_passed"]}, все прошли.',
        '- Проверены хеши исходников, нормировка гистограмм, монотонность и конечное значение ECDF.',
        '',
        '## Файлы',
        '',
        'В папке сохранены итоговый отчёт, графики, статистика и результаты симуляции.',
        '',
        '- `hist/` — 7 сравнительных нормированных гистограмм; `ecdf/` — 7 отдельных графиков ECDF.',
        '  На графиках две кривые: исходные аннотации и результат V2. Центральный интервал содержит',
        '  не менее 99% каждой выборки; справа показан полный диапазон. Для хвостов гистограммы',
        '  используется логарифмическая шкала плотности. PDF не создаются.',
        '- [statistics.json](statistics.json) / [statistics.csv](statistics.csv) — статистики, квантили, частоты и параметры.',
        '- [geometry_statistics.json](geometry_statistics.json) — проверки анатомических масок и сохранения геометрии.',
        '- [validation.json](validation.json) — результаты воспроизведения опытов, проверки графиков и тестов.',
        '- [simulation.npz](simulation.npz) — результаты каждого опыта: исходные и результирующие S пяти уровней,',
        '  max_shift, image_id, status, selected_gap, sign, sampled_ratio, boundary_fraction, boundary_limited, delta_xy.',
        '  selected_gap: 0..4 по порядку уровней, −1 до выбора; коды status приведены в statistics.json.',
        '  delta_xy — применённый перенос; при пропуске нулевой.',
        '',
        '## Воспроизведение',
        '',
        'Из корня проекта:',
        '',
        '```bash',
        '/home/PavYtr/miniconda3/envs/mmpose/bin/python tools/vertebrae_shift_v2_distribution/simulate.py '
        f'--config {stats["config"]} --experiments {stats["experiments"]} --seed {stats["seed"]} '
        f'--bins {stats.get("bins", 100)} --output-dir {folder} '
        f'--cache-dir {simulate.CACHE} --max-shift-mode {stats.get("max_shift_mode", "algebraic")}',
        '/home/PavYtr/miniconda3/envs/mmpose/bin/python tools/vertebrae_shift_v2_distribution/verify_geometry.py '
        f'--output-dir {folder}',
        '/home/PavYtr/miniconda3/envs/mmpose/bin/python tools/vertebrae_shift_v2_distribution/validate_results.py '
        f'--output-dir {folder}',
        '```',
        '',
        'Train/test-разбиение, исходные аннотации и реализация аугментации не изменялись.',
    ]
    geometry_path = folder / 'geometry_statistics.json'
    if geometry_path.exists():
        c = json.loads(geometry_path.read_text())
        plate_error = max(p['max_abs_change_px'] for p in c['plate_lengths'].values())
        relative_error = max(p['max_relative_change'] for p in c['plate_lengths'].values())
        section = [
            '## Анатомическая корректность и сохранение геометрии', '',
            'Ожидаемые маски предвычислены по `KEYPOINT_NAMES`: выше разреза точки движутся, '
            'ниже — неподвижны. Геометрическая полуплоскость должна совпадать с этой маской '
            'на всех размеченных точках (`visibility > 0`). Иначе V2 пропускается без повторного выбора.', '',
            f'Проверены все **{c["exhaustive_combinations"]} комбинаций** снимка и разреза. '
            f'Отклонённые разрезы: **{c["rejected_combinations"]} на {c["rejected_images"]} снимках**. '
            f'В {stats["experiments"]:,} опытах: **{t["status_counts"]["anatomy_skip"]}** анатомических пропусков.', '',
            f'- Проверены **{c["plate_length_measurements"]:,}** длин пластин по координатам после записи float32.',
            f'- Максимальное изменение длины: **{plate_error:.9f} px**, относительное — **{relative_error:.3g}**. '
            f'Изменений больше {c["plate_length_tolerance_px"]} px нет.',
            f'- Изменений невыбранных уровней с `|ΔS| > {c["nonselected_shift_tolerance"]:g}`: '
            f'**{c["nonselected_changed_events"]}**; максимум `|ΔS| = {c["nonselected_max_abs_change"]:.3g}`.',
            f'- Максимальная ошибка `S′ = S + sign · effective_ratio · κ`: '
            f'**{c["linear_formula_max_abs_error"]:.3g}**.', '',
            'Подробные результаты: [geometry_statistics.json](geometry_statistics.json).', '',
        ]
        lines[4:4] = section
    (folder / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (folder / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')


if __name__ == '__main__':
    main()
