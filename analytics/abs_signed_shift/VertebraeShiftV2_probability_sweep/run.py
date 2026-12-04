"""Reproduce four independent million-trial V2 runs and compare with raw test."""
from pathlib import Path
import csv
import hashlib
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/vertebrae-shift-matplotlib')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance
from tools.vertebrae_shift_v2_distribution import simulate

PROBS = (.4, .6, .8, 1.)
NAMES = (*simulate.LEVELS, 'all_levels', 'max_shift')
DATA = ROOT / 'data/LumbarCoco2000SignedMaxAbsShiftTails/annotations'


def baseline(split):
    path = DATA / f'lumbar_keypoints_{split}.json'
    records, _ = simulate.load_images([path])
    ids, values = [], []
    for rec in sorted(records.values(), key=lambda r: r['image']['id']):
        assert len(rec['annotations']) == 1
        ann = next(iter(rec['annotations'].values()))
        kp = np.asarray(ann['keypoints'], dtype=np.float32)
        stored = dict(ann, keypoints=kp.tolist())
        values.append([simulate.measure_pair(stored, rec['image'], pair)
                       for pair in simulate.PAIR_INDICES])
        ids.append(rec['image']['id'])
    values = np.asarray(values)
    assert np.isfinite(values).all()
    return np.asarray(ids), values


def series(values, i):
    return (values[:, i] if i < 5 else values.ravel() if i == 5 else
            simulate.max_shift(values, 'signed-max-abs'))


def run():
    processes = []
    for p in PROBS:
        folder = OUT / f'prob_{p:.1f}'
        folder.mkdir(parents=True, exist_ok=True)
        config = folder / 'config.py'
        if not (folder / 'statistics.json').exists():
            config.write_text(
                '"""Coordinate simulation only; not a model training config."""\n'
                'train_dataloader = dict(dataset=dict(\n'
                "    data_root='data/LumbarCoco2000SignedMaxAbsShiftTails/',\n"
                "    ann_file='annotations/lumbar_keypoints_train.json',\n"
                "    data_prefix=dict(img='images/'),\n"
                f"    pipeline=[dict(type='VertebraeShiftV2', prob={p},\n"
                '        negative_shift_ratio_range=(0.0, 0.3),\n'
                '        positive_shift_ratio_range=(0.0, 0.35))]))\n')
            log = (folder / 'simulation.log').open('w')
            command = [sys.executable, str(ROOT / 'tools/vertebrae_shift_v2_distribution/simulate.py'),
                       '--config', str(config), '--experiments', '1000000', '--seed', '21',
                       '--max-shift-mode', 'signed-max-abs', '--output-dir', str(folder),
                       '--cache-dir', str(folder / 'cache')]
            processes.append((subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log, p))
    for process, log, p in processes:
        code = process.wait()
        log.close()
        if code:
            raise RuntimeError(f'prob={p} simulation failed; see simulation.log')
        print(f'prob={p}: simulation complete', flush=True)
    for p in PROBS:
        folder = OUT / f'prob_{p:.1f}'
        if not (folder / 'cache/validation.json').exists():
            with (folder / 'validation.log').open('w') as log:
                subprocess.run([sys.executable, str(ROOT / 'tools/vertebrae_shift_v2_distribution/validate_results.py'),
                                '--output-dir', str(folder)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not (folder / 'geometry_statistics.json').exists():
            with (folder / 'geometry.log').open('w') as log:
                subprocess.run([sys.executable, str(ROOT / 'tools/vertebrae_shift_v2_distribution/verify_geometry.py'),
                                '--output-dir', str(folder)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        report = folder / 'REPORT.md'
        report.write_text(report.read_text().replace('(../../../tools/', '(../../../../tools/').replace(
            f'(../../../{config_relative(folder)})', '(config.py)'))
        print(f'prob={p}: validation passed', flush=True)
    compare()


def config_relative(folder):
    return (folder / 'config.py').relative_to(ROOT).as_posix()


def compare():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    train_ids, train = baseline('train')
    test_ids, test = baseline('test')
    assert len(train_ids) == 1600 and len(test_ids) == 200
    assert not set(train_ids) & set(test_ids)
    np.savez_compressed(OUT / 'baselines.npz', train_ids=train_ids, train=train,
                        test_ids=test_ids, test=test)
    augmented, stats, validations = {}, {}, {}
    sampled = None
    for p in PROBS:
        folder = OUT / f'prob_{p:.1f}'
        stats[p] = json.loads((folder / 'statistics.json').read_text())
        validations[p] = json.loads((folder / 'cache/validation.json').read_text())
        assert validations[p]['passed']
        assert stats[p]['params'] == dict(prob=p, negative_shift_ratio_range=[0., .3], positive_shift_ratio_range=[0., .35])
        with np.load(folder / 'simulation.npz') as data:
            np.testing.assert_array_equal(data['before'], train[data['image_index']])
            if sampled is None:
                sampled = data['image_index'].copy()
            np.testing.assert_array_equal(sampled, data['image_index'])
            augmented[p] = data['after'].copy()
    (OUT / 'hist').mkdir(exist_ok=True)
    (OUT / 'ecdf').mkdir(exist_ok=True)
    rows, histograms = [], {}
    colors = ['#3574b3', '#29a383', '#d99024', '#8e5cb5']
    for i, name in enumerate(NAMES):
        original, target = series(train, i), series(test, i)
        variants = {p: series(v, i) for p, v in augmented.items()}
        edges = np.linspace(min(original.min(), target.min(), *(v.min() for v in variants.values())),
                            max(original.max(), target.max(), *(v.max() for v in variants.values())), 101)
        histograms[name + '_edges'] = edges
        target_hist = np.histogram(target, edges, density=True)[0]
        fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True, sharey=True, layout='constrained')
        for ax, (p, values), color in zip(axes.flat, variants.items(), colors):
            for label, v, c, lw in [('Original test (200 images)', target, '#cf3a36', 2),
                                    ('Original train (1600 images)', original, '#555555', 1.2),
                                    (f'Train + V2, p={p:.1f}', values, color, 1.7)]:
                density = np.histogram(v, edges, density=True)[0]
                assert np.isclose(np.sum(density * np.diff(edges)), 1.)
                ax.stairs(density, edges, label=label, color=c, linewidth=lw)
            ax.set_title(f'p = {p:.1f}')
            ax.set_xlabel('Signed relative shift S')
            ax.set_ylabel('Probability density')
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=.2)
            ax.legend(fontsize=9)
        fig.suptitle(name + ': augmented train vs original test; common bins')
        fig.savefig(OUT / 'hist' / f'{name}.png', dpi=160)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(11, 6), layout='constrained')
        for label, v, color in [('Original test', target, '#cf3a36'), ('Original train', original, '#555555')] + [
                (f'V2 p={p:.1f}', v, c) for (p, v), c in zip(variants.items(), colors)]:
            x, count = np.unique(v, return_counts=True)
            y = np.cumsum(count) / len(v)
            assert y[-1] == 1 and np.all(np.diff(y) > 0)
            ax.step(x, y, where='post', label=label, color=color)
        ax.set(title=name, xlabel='Signed relative shift S', ylabel='ECDF')
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
        ax.legend()
        fig.savefig(OUT / 'ecdf' / f'{name}.png', dpi=160)
        plt.close(fig)
        for label, values in [('train', original), *[(f'{p:.1f}', v) for p, v in variants.items()]]:
            density = np.histogram(values, edges, density=True)[0]
            histograms[f'{name}_{label}'] = density
            rows.append(dict(measurement=name, probability=label, count=len(values),
                             mean=float(values.mean()), std=float(values.std()),
                             minimum=float(values.min()), maximum=float(values.max()),
                             q01=float(np.quantile(values, .01)), q99=float(np.quantile(values, .99)),
                             wasserstein_to_test=float(wasserstein_distance(values, target)),
                             ks_to_test=float(ks_2samp(values, target, method='asymp').statistic),
                             histogram_overlap=float(np.sum(np.minimum(density, target_hist) * np.diff(edges)))))
        histograms[name + '_test'] = target_hist
    np.savez_compressed(OUT / 'comparison_histograms.npz', **histograms)
    with (OUT / 'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    test_max = series(test, 6)
    negative, positive = float(test_max[test_max < 0].max()), float(test_max[test_max > 0].min())
    tail_rows = []
    for label, values in [('test', test_max), ('train', series(train, 6)),
                          *[(f'{p:.1f}', series(v, 6)) for p, v in augmented.items()]]:
        tail_rows.append(dict(probability=label, negative_tail=float(np.mean(values <= negative)),
                              positive_tail=float(np.mean(values >= positive)),
                              center=float(np.mean((values > negative) & (values < positive))),
                              outside_test_range=float(np.mean((values < test_max.min()) | (values > test_max.max())))))
    result = dict(experiments_per_probability=1000000, seed=21, probabilities=PROBS,
                  test_images=len(test), train_images=len(train), common_sampled_images=True,
                  tail_thresholds_float32=dict(negative=negative, positive=positive),
                  tail_fractions=tail_rows, metrics=rows,
                  source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in [DATA / f'lumbar_keypoints_{s}.json' for s in ('train', 'test')] + [Path(__file__)]},
                  validation=dict(all_runs_passed=True, disjoint_train_test=True,
                                  common_histogram_edges=True, histogram_integrals_verified=True,
                                  baseline_recomputed_from_annotations=True))
    (OUT / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    write_report(rows, tail_rows, stats, validations, negative, positive)
    print('Comparison and REPORT.md complete', flush=True)


def write_report(rows, tails, stats, validations, negative, positive):
    max_rows = [r for r in rows if r['measurement'] == 'max_shift']
    lines = ['# VertebraeShiftV2: вероятность применения и сравнение с исходным test', '',
             'Четыре прогона по 1 000 000 опытов на train, вероятности **0.4, 0.6, 0.8, 1.0**. '
             'Сравнение выполнено с исходными 200 снимками test без аугментации.', '',
             '## Методика', '',
             '- Split: `LumbarCoco2000SignedMaxAbsShiftTails`; train 1600, test 200, пересечений ID нет.',
             '- V2: negative `[0, 0.3]`, positive `[0, 0.35]`; направление равновероятно. Только V2.',
             '- Seed 21 в каждом прогоне. Одинаковая последовательность выбранных train-снимков с возвращением. '
             'Каждый опыт начинается с исходных координат; смещения не накапливаются. '
             'Реализации случайных переносов между вероятностями различаются из-за потребления RNG.',
             '- S рассчитано заново из COCO-аннотаций с float32, как в существующем симуляторе; '
             '`max_shift = S[argmax(abs(S))]` с сохранением знака. Диапазон V2 ограничивает перенос, а не итоговое S.',
             '- Для каждого измерения все вероятности, train и test используют общие 100 столбцов, '
             'полный диапазон без отсечения и плотность с интегралом 1. ECDF рассчитаны без группировки.',
             '- Wasserstein — расстояние в единицах S, KS — максимальная разница ECDF; меньше означает ближе. '
             'Перекрытие гистограмм — интеграл минимума плотностей; больше означает ближе и зависит от bins. '
             'P-value не используется: миллион аугментаций не является миллионом независимых пациентов.', '',
             'Test здесь служит описательным сравнением. Эти результаты не являются оценкой качества модели '
             'и не задают выбор параметров по test; для выбора вероятности нужна validation.', '',
             '## Фактическое применение', '',
             '| p | Применено | Доля | Анатомические пропуски | Ограничено границами |',
             '| --- | ---: | ---: | ---: | ---: |']
    for p, s in stats.items():
        t = s['telemetry']
        lines.append(f'| {p:.1f} | {t["applied"]["count"]:,} | {100*t["applied"]["frequency"]:.4f}% | '
                     f'{t["status_counts"]["anatomy_skip"]} | {t["boundary_limited_all"]["count"]} |')
    lines += ['', '## Сходство signed max-abs с test', '',
              '| p / исходный train | Wasserstein | KS | Перекрытие | Min S | Max S |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in max_rows:
        lines.append(f'| {r["probability"]} | {r["wasserstein_to_test"]:.6f} | {r["ks_to_test"]:.6f} | '
                     f'{100*r["histogram_overlap"]:.2f}% | {100*r["minimum"]:.3f}% | {100*r["maximum"]:.3f}% |')
    lines += ['', '## Масса в хвостах test', '',
              f'Границы по исходному test в float32: S ≤ {negative:.10f} и S ≥ {positive:.10f}. '
              'Центр — промежуток между ними. Границы отличаются от исходного float64 на погрешность приведения.', '',
              '| Выборка / p | Отрицательный хвост | Положительный хвост | Центр | Вне min/max test |',
              '| --- | ---: | ---: | ---: | ---: |']
    for r in tails:
        lines.append(f'| {r["probability"]} | {100*r["negative_tail"]:.3f}% | {100*r["positive_tail"]:.3f}% | '
                     f'{100*r["center"]:.3f}% | {100*r["outside_test_range"]:.3f}% |')
    variants = [r for r in max_rows if r['probability'] != 'train']
    best_w = min(variants, key=lambda r: r['wasserstein_to_test'])
    best_ks = min(variants, key=lambda r: r['ks_to_test'])
    lines += ['', '## Выводы', '',
              f'Среди четырёх вариантов минимальное расстояние Wasserstein до test у p={best_w["probability"]} '
              f'({best_w["wasserstein_to_test"]:.6f}); минимальный KS у p={best_ks["probability"]} '
              f'({best_ks["ks_to_test"]:.6f}). Это описание сходства распределений, а не рекомендация для обучения.',
              'Доля в хвостах и оставшаяся масса в центре приведены отдельно: увеличение вероятности '
              'применения не означает совпадения с test, который целиком состоит из двух крайних хвостов. '
              'V2 выбирает один промежуток; даже при p=1 итоговый signed max-abs может оставаться в центре. '
              'Анатомические пропуски и проверки границ снижают фактическую частоту применения.', '',
              '## Гистограммы и ECDF', '']
    for name in NAMES:
        lines += [f'### {name}', '', f'![{name}](hist/{name}.png)', '', f'[ECDF](ecdf/{name}.png)', '']
    lines += ['## Проверки и воспроизведение', '',
              'Для каждого прогона проверены 10 000 точных повторов, исходные хеши, размеры 1600 изображений, '
              'интегралы гистограмм и монотонность ECDF. Редкие случаи сверены с исходным transform; '
              'существующие тесты проходят. Исходные train/test заново измерены и проверены на отсутствие пересечений.', '']
    for p, v in validations.items():
        lines.append(f'- p={p:.1f}: {v["replayed_trials"]:,} повторов, '
                     f'{v["rare_cases_verified_against_original"]} редких случаев, '
                     f'{v["existing_unit_tests_passed"]} тестов. [Проверка](prob_{p:.1f}/cache/validation.json), '
                     f'[отчёт прогона](prob_{p:.1f}/REPORT.md).')
    lines += ['', 'Все метрики по семи измерениям: [CSV](comparison.csv), [JSON](comparison.json). '
              'Плотности и общие bins: [NPZ](comparison_histograms.npz). '
              'Исходные измерения: [NPZ](baselines.npz).', '',
              '```bash', 'cd /home/PavYtr/Projects/cv',
              '/home/PavYtr/miniconda3/envs/mmpose/bin/python analytics/abs_signed_shift/VertebraeShiftV2_probability_sweep/run.py',
              '```', '', 'Повторный запуск использует завершённые прогоны и пересобирает сравнение. '
              'Для полного повтора используйте новую копию каталога без результатов.', '']
    (OUT / 'REPORT.md').write_text('\n'.join(lines))
    original_report = OUT.parent / 'VertebraeShiftV2_distribution_train/REPORT.md'
    marker = '\n## Сравнение вероятностей 0.4, 0.6, 0.8, 1.0 с исходным test\n'
    previous = original_report.read_text().split(marker)[0].rstrip().replace(
        'reports/abs_signed_shift/VertebraeShiftV2_distribution_train',
        'analytics/abs_signed_shift/VertebraeShiftV2_distribution_train')
    original_report.write_text(previous + '\n' + marker + '\n'
        'Выполнены четыре дополнительных прогона по 1 000 000 опытов с seed=21; '
        'диапазоны V2 сохранены: negative `[0, 0.3]`, positive `[0, 0.35]`. '
        'Результаты сопоставлены с исходным test (200 снимков без аугментации) '
        'на общих bins с нормировкой плотности.\n\n'
        f'Среди этих вариантов минимальное Wasserstein для signed max-abs у p={best_w["probability"]} '
        f'({best_w["wasserstein_to_test"]:.6f}), минимальный KS у p={best_ks["probability"]} '
        f'({best_ks["ks_to_test"]:.6f}). Это описание распределений, '
        'не оценка качества модели и не выбор параметров по test.\n\n'
        '[Полный сравнительный отчёт, гистограммы и ECDF]'
        '(../VertebraeShiftV2_probability_sweep/REPORT.md).\n')


if __name__ == '__main__':
    run()
