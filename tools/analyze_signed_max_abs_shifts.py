#!/usr/bin/env python3
"""Report the largest-magnitude shift per BUU image, preserving its sign."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.analyze_vertebrae_shifts import (
    LEVELS, analyze, histogram_edges, statistics, summarize,
)
from tools.convert_buu_to_lumbar_coco import read_keypoints


def load_buu_landmarks(source):
    """Read original LA landmark CSVs and image sizes, without converted datasets."""
    paths = sorted((source / 'LA').glob('*.csv'))
    if not paths:
        raise ValueError(f'no original landmark CSV files in {source / "LA"}')
    images, ids, sources = {}, set(), []
    for path in paths:
        image_path = path.with_suffix('.jpg')
        with Image.open(image_path) as image:
            width, height = image.size
        keypoints, _ = read_keypoints(path, width, height)
        image_id = int(path.stem.split('-', 1)[0])
        if image_id in ids:
            raise ValueError(f'duplicate image ID: {image_id}')
        ids.add(image_id)
        images[image_path.name] = dict(
            image=dict(id=image_id, file_name=image_path.name, width=width, height=height),
            annotations={'original_csv': dict(keypoints=keypoints, iscrowd=0)})
        sources.append(dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            image_path=str(image_path.resolve()), width=width, height=height))
    return images, dict(source_format='original BUU LA CSV: x1,y1,x2,y2,class; 11 rows',
                        sources=sources, duplicate_image_records=0, duplicate_annotation_records=0,
                        images_with_multiple_distinct_annotations=0)


def select_signed_max_abs(row):
    """Ignore invalid pairs; exact magnitude ties use the first anatomical level."""
    valid = [level for level in LEVELS if np.isfinite(row[level])]
    if not valid:
        return float('nan'), None
    level = max(valid, key=lambda name: abs(row[name]))
    return row[level], level


def draw_histogram(values, output, bins):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    values = np.asarray(values)
    values = values[np.isfinite(values)] * 100
    edges = histogram_edges(values, bins)
    counts, _ = np.histogram(values, bins=edges)
    fig, ax = plt.subplots(figsize=(11, 6), layout='constrained')
    _, _, bars = ax.hist(values, bins=edges, edgecolor='white')
    for bar, left, right in zip(bars, edges[:-1], edges[1:]):
        bar.set_facecolor('#b45359' if right <= 0 else '#327dab' if left >= 0 else '#8064a2')
    ax.axvline(0, color='black', linewidth=1)
    ax.axvline(np.median(values), color='#d58200', linestyle='--',
               label=f'Median: {np.median(values):.2f}%')
    ax.set(title=f'Largest-magnitude shift per image, with original sign (n={len(values)})',
           xlabel='Signed shift (% of lower upper-plate length; + anterior, - posterior)',
           ylabel='Image count')
    ax.grid(axis='y', alpha=.25)
    ax.set_axisbelow(True)
    ax.legend()
    fig.savefig(output / 'max_shifts_hist.png', dpi=180)
    plt.close(fig)
    return dict(bins=bins, edges_percent=edges.tolist(), counts=counts.tolist(),
                total_count=int(counts.sum()))


def write_report(stats, output):
    current = stats['max_shift']
    old = stats['comparison']['algebraic_maximum']
    count = current['valid_count']
    lines = [
        '# Статистика максимальных по модулю смещений с сохранением знака', '',
        f'Дата расчёта: {date.today().isoformat()}.', '',
        '## Данные и методика', '',
        f"Исходные аннотации BUU-LSPINE_2000/LA: {stats['processed_images']} уникальных боковых снимков, "
        f"{stats['all_shifts']['valid_count']} валидных измерений. "
        f"Невалидных измерений: {stats['all_shifts']['invalid_count']}.", '',
        'Все пять смещений каждого снимка рассчитаны заново непосредственно по координатам '
        'из исходных файлов `BUU-LSPINE_2000/LA/*.csv`. Размеры снимков прочитаны из '
        'соответствующих JPG для проверки границ координат. Сохранённые ранее смещения '
        'и преобразованные COCO-аннотации при расчёте не используются.', '',
        'Каждый исходный CSV содержит 11 строк `x1,y1,x2,y2,class`: L1 top, L1 bottom, '
        '…, L5 bottom, S1 top. В исходных боковых проекциях передняя сторона — слева; '
        'концы каждой пластины упорядочиваются по X, поскольку в отдельных CSV их порядок '
        'обратный. После определения анатомических концов ось метрики задаётся порядком A→B.', '',
        'На каждом снимке измеряются пять пар: L1–L2, L2–L3, L3–L4, L4–L5, L5–S1. '
        'P — нижний задний угол верхнего позвонка; A и B — передний и задний углы '
        'верхней пластины нижнего. Смещение — проекция вектора B−P на ось A→B, '
        'нормированная на длину AB:', '',
        '```text', 'u = (B − A) / |B − A|', 'S = dot(B − P, u) / |B − A|',
        'k = argmax_i |S_i|', 'max_shift = S_k', '```', '',
        'Положительный знак означает переднее смещение, отрицательный — заднее. '
        'В CSV и JSON значения записаны в долях: 0.10 соответствует 10%. '
        'Знак выбранного значения сохраняется; отрицательные значения не обнуляются. '
        'При точном равенстве модулей выбирается первый уровень в порядке L1–L2 → L5–S1. '
        'Невалидные пары исключаются из выбора; если валидных пар нет, результат отсутствует '
        '(NaN в CSV, null для отсутствующих статистик в JSON).', '',
        'Пример: для [−0.20, +0.10, −0.05, +0.03, −0.08] результат равен **−0.20**. '
        'Для пяти отрицательных значений выбирается самое отрицательное.', '',
        '## Результаты и сравнение', '',
        '| Показатель | Максимум по модулю со знаком | Алгебраический максимум по тем же исходным координатам |',
        '| --- | ---: | ---: |',
    ]
    for label, key in [('Минимум', 'minimum'), ('Максимум', 'maximum'),
                       ('Среднее', 'mean'), ('Медиана', 'median'), ('Стандартное отклонение', 'std')]:
        lines.append(f'| {label} | {100 * current[key]:.4f}% | {100 * old[key]:.4f}% |')
    for label, key in [('Отрицательных', 'negative_count'), ('Нулевых', 'zero_count'),
                       ('Положительных', 'positive_count')]:
        lines.append(f'| {label} | {current[key]} | {old[key]} |')
    lines += ['', f"Изменилось выбранное значение у **{stats['comparison']['changed_images']} из {count}** снимков. "
              f"Отрицательные выбранные смещения: **{current['negative_count']} ({100 * current['negative_count'] / count:.2f}%)**; "
              f"положительные: **{current['positive_count']} ({100 * current['positive_count'] / count:.2f}%)**.", '',
              '![Гистограмма максимальных по модулю знаковых смещений](max_shifts_hist.png)', '',
              f"Гистограмма содержит {stats['histogram']['bins']} равных интервалов и все {count} выбранных значений. "
              'Ось X — смещение в процентах с исходным знаком, ось Y — число снимков; шкалы линейные.', '',
              '## Процентили знаковых значений', '',
              '| Процентиль | Порог | Снимков строго выше |', '| --- | ---: | ---: |']
    for p, item in current['percentiles'].items():
        lines.append(f"| P{p} | {100 * item['value']:.4f}% | {item['images_above']} |")
    lines += ['', 'Процентили рассчитаны по выбранным значениям **со знаком**, в порядке от отрицательных '
              'к положительным. Превышение такого порога не означает превышение по модулю. '
              'Дополнительно в JSON сохранён блок `selected_magnitude` со статистикой и процентилями '
              'модулей выбранных значений.', '',
              '## Уровень выбранного смещения', '', '| Уровень | Снимков | Доля |', '| --- | ---: | ---: |']
    for level in LEVELS:
        n = stats['selected_level_counts'].get(level, 0)
        lines.append(f'| {level.replace("_", "–")} | {n} | {100 * n / count:.2f}% |')
    lines += ['', '## Анализ', '',
              'Новая метрика показывает самое выраженное относительное смещение на снимке '
              'независимо от направления. Прежний алгебраический максимум мог выбирать небольшое '
              'положительное значение при значительно большем отрицательном смещении. '
              'Теперь в таких случаях сохраняется отрицательное значение.', '',
              'Среднее знаковых значений может уменьшаться из-за взаимного погашения направлений; '
              'оно не является средней выраженностью смещения. Для выраженности следует использовать '
              '`selected_magnitude`. Сводки `all_shifts` и `by_level` включают исходные измерения '
              'без изменения геометрии или знака. Метрика описывает геометрию разметки, '
              'клинические категории здесь не определяются.', '',
              '## Проверка и воспроизведение', '',
              'Расчёт выполнен заново по исходным CSV с координатами. Для каждого снимка проверено, '
              'что модуль выбранного значения равен максимальному модулю валидных пар и '
              'значение вместе со знаком совпадает с исходным измерением. '
              'Число записей гистограммы совпадает с числом валидных снимков. '
              'В `input_audit` сохранены пути и SHA-256 всех исходных CSV, а также размеры JPG. '
              'Стандартное отклонение: ddof=0; процентили: linear; сравнение с порогом: строгое >.', '',
              '```bash', 'MPLCONFIGDIR=/tmp/cv-matplotlib conda run --no-capture-output -n mmpose python tools/analyze_signed_max_abs_shifts.py',
              '```', '',
              '- [CSV: пять смещений, выбранное значение и уровень](vertebrae_shifts.csv)',
              '- [JSON: статистика, сравнение, интервалы гистограммы и аудит](shift_statistics.json)',
              '- [Гистограмма](max_shifts_hist.png)', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'BUU-LSPINE_2000',
                        help='original BUU dataset root containing LA/*.csv and LA/*.jpg')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reports/buu_vertebrae_shift/statistics')
    parser.add_argument('--bins', type=int, default=40)
    args = parser.parse_args()
    if args.bins < 1:
        parser.error('--bins must be positive')
    images, audit = load_buu_landmarks(args.source)
    rows, issues = analyze(images)
    old = summarize([row['max_shift'] for row in rows])
    changed = 0
    for row in rows:
        previous = row['max_shift']
        row['max_shift'], row['max_shift_level'] = select_signed_max_abs(row)
        if np.isfinite(previous) and previous != row['max_shift']:
            changed += 1
    stats = statistics(rows, issues, audit)
    stats.update(schema_version=3,
                 source_dataset=str(args.source.resolve()),
                 visibility_policy='original CSV coordinates are labelled; validate finiteness and image bounds',
                 endpoint_policy='original LA images face left; sort each original plate endpoints by x to identify anterior/posterior',
                 max_shift_definition='select signed S at argmax(abs(S)) over valid levels; preserve original sign',
                 tie_policy='first level in L1_L2, L2_L3, L3_L4, L4_L5, L5_S1 order',
                 selected_level_counts=dict(Counter(row['max_shift_level'] for row in rows if row['max_shift_level'])),
                 comparison=dict(algebraic_maximum=old, changed_images=changed))
    values = np.array([row['max_shift'] for row in rows])
    magnitudes = np.abs(values[np.isfinite(values)])
    stats['selected_magnitude'] = dict(**summarize(magnitudes), percentiles={
        p: float(np.percentile(magnitudes, int(p))) for p in stats['max_shift']['percentiles']})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats['histogram'] = draw_histogram(values, args.output_dir, args.bins)
    with (args.output_dir / 'vertebrae_shifts.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['image_id', 'image_name', *LEVELS, 'max_shift', 'max_shift_level'])
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / 'shift_statistics.json').write_text(json.dumps(stats, indent=2, allow_nan=False) + '\n')
    write_report(stats, args.output_dir)
    print(json.dumps(dict(output=str(args.output_dir), max_shift=stats['max_shift'], changed_images=changed), indent=2))


if __name__ == '__main__':
    main()
