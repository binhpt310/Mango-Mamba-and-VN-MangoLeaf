#!/usr/bin/env python3
"""Tổng hợp độ đo của các lượt VN-MangoLeaf (curriculum, scratch) từ results/<lượt>/training_results.json.

Chỉ lấy độ đo đánh giá. Điểm trên tập kiểm tra (test) là kết quả chính; tập validation chỉ để tham khảo
vì dùng để chọn checkpoint. Độ lệch chuẩn là độ lệch chuẩn mẫu (ddof=1) trên các seed.
Ghi ra summary/: runs.csv, per_class.csv, summary.md, summary.json, figures/.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 2024, 3333)
ARMS = {
    'curriculum': 'vn_grouped_curriculum_phase3_seed_{}',
    'scratch': 'vn_grouped_scratch_seed_{}',
}
ARM_LABEL = {'curriculum': 'Curriculum (nạp checkpoint giai đoạn 2)', 'scratch': 'Scratch (chỉ VN-MangoLeaf)'}
# (khóa, nhãn, đơn vị): độ đo cấp lượt chạy
METRICS = [
    ('test_acc', 'Accuracy', '%'),
    ('test_precision_macro', 'Precision (macro)', '%'),
    ('test_recall_macro', 'Recall (macro)', '%'),
    ('test_f1_macro', 'F1 (macro)', '%'),
    ('test_f1_weighted', 'F1 (weighted)', '%'),
    ('test_loss', 'Loss', ''),
    ('test_errors', 'Số ảnh sai', 'ảnh'),
]
VAL_METRICS = [('val_acc', 'Accuracy', '%'), ('val_f1_weighted', 'F1 (weighted)', '%')]


def run_row(arm, seed, j, n_test):
    t, v, pc = j['test_metrics'], j['validation_metrics'], j['test_per_class_metrics']
    return {
        'arm': arm, 'seed': seed,
        'test_acc': t['accuracy'] * 100,
        'test_precision_macro': float(np.mean(pc['precision'])) * 100,
        'test_recall_macro': float(np.mean(pc['recall'])) * 100,
        'test_f1_macro': float(np.mean(pc['f1_score'])) * 100,
        'test_precision_weighted': t['precision'] * 100,
        'test_recall_weighted': t['recall'] * 100,
        'test_f1_weighted': t['f1_score'] * 100,
        'test_loss': t['loss'],
        'test_errors': int(round((1 - t['accuracy']) * n_test)),
        'val_acc': v['accuracy'] * 100,
        'val_f1_weighted': v['f1_score'] * 100,
        'params': j['total_parameters'], 'model_size_mb': j['model_size_mb'],
    }


def mean_sd(values):
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else float('nan')


def fmt(values, nd=2):
    if not len(values):
        return 'chưa có'
    m, s = mean_sd(values)
    return f'{m:.{nd}f} ± {s:.{nd}f}' if len(values) > 1 else f'{m:.{nd}f}'


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join('---' for _ in header) + '|']
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def compare(a, b, key):
    """curriculum (a) so với scratch (b): hiệu trung bình, Welch (độc lập) và ghép cặp theo seed."""
    xa = [r[key] for r in a]
    xb = [r[key] for r in b]
    if len(xa) < 2 or len(xb) < 2:
        return None
    res = {'diff': float(np.mean(xa) - np.mean(xb)), 'welch_p': float(stats.ttest_ind(xa, xb, equal_var=False).pvalue)}
    sa, sb = {r['seed']: r[key] for r in a}, {r['seed']: r[key] for r in b}
    common = sorted(set(sa) & set(sb))
    if len(common) >= 3:
        d = [sa[s] - sb[s] for s in common]
        res['paired_n'] = len(common)
        res['paired_diff'] = float(np.mean(d))
        res['paired_p'] = float(stats.ttest_rel([sa[s] for s in common], [sb[s] for s in common]).pvalue)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, default=ROOT / 'results')
    ap.add_argument('--out', type=Path, default=ROOT / 'summary')
    a = ap.parse_args()

    n_test = sum(f.is_file() for f in (ROOT / 'data/vn_mangoleaf_grouped/test').rglob('*'))
    runs, per_class, missing, class_names = [], [], [], None
    (a.out / 'figures').mkdir(parents=True, exist_ok=True)
    for arm, tpl in ARMS.items():
        for seed in SEEDS:
            d = a.results / tpl.format(seed)
            p = d / 'training_results.json'
            if not p.is_file():
                missing.append(f'{arm} seed {seed}')
                continue
            j = json.loads(p.read_text(encoding='utf-8'))
            runs.append(run_row(arm, seed, j, n_test))
            pc = j['test_per_class_metrics']
            class_names = class_names or pc['class_names']
            for i, c in enumerate(pc['class_names']):
                per_class.append({'arm': arm, 'seed': seed, 'class': c, 'precision': pc['precision'][i] * 100,
                                  'recall': pc['recall'][i] * 100, 'f1': pc['f1_score'][i] * 100})
            for img in ('confusion_matrix_test.png', 'training_curves.png'):
                if (d / img).is_file():
                    shutil.copy2(d / img, a.out / 'figures' / f'{arm}_seed_{seed}_{img}')

    for name, rows in (('runs.csv', runs), ('per_class.csv', per_class)):
        if rows:
            with (a.out / name).open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    by = {arm: [r for r in runs if r['arm'] == arm] for arm in ARMS}
    md = [f'# Tổng hợp độ đo VN-MangoLeaf (split theo nhóm ảnh gốc)\n',
          f'Tập kiểm tra: {n_test} ảnh gốc. Precision, Recall, F1 (macro) là trung bình không trọng số của 7 lớp; '
          f'(weighted) là trung bình theo số mẫu mỗi lớp. Độ lệch chuẩn là độ lệch chuẩn mẫu trên các seed.\n']
    if missing:
        md.append(f'**Thiếu kết quả:** {", ".join(missing)}.\n')

    md.append('## 1. Từng lượt chạy (tập kiểm tra)\n')
    md.append(table(['Nhánh', 'Seed', 'Accuracy (%)', 'Precision macro (%)', 'Recall macro (%)', 'F1 macro (%)', 'Loss', 'Ảnh sai'],
                    [[r['arm'], r['seed'], f"{r['test_acc']:.2f}", f"{r['test_precision_macro']:.2f}",
                      f"{r['test_recall_macro']:.2f}", f"{r['test_f1_macro']:.2f}", f"{r['test_loss']:.4f}",
                      f"{r['test_errors']}/{n_test}"] for r in runs]))

    md.append('\n## 2. Trung bình ± độ lệch chuẩn theo nhánh (tập kiểm tra)\n')
    md.append(table(['Độ đo'] + [f'{arm} (n={len(by[arm])})' for arm in ARMS] + ['Min - Max curriculum', 'Min - Max scratch'],
                    [[f'{lab} ({u})' if u else lab] + [fmt([r[k] for r in by[arm]], 4 if k == 'test_loss' else 2) for arm in ARMS]
                     + [(f"{min(r[k] for r in by[arm]):.{4 if k == 'test_loss' else 2}f} - "
                         f"{max(r[k] for r in by[arm]):.{4 if k == 'test_loss' else 2}f}" if by[arm] else 'chưa có')
                        for arm in ARMS] for k, lab, u in METRICS]))

    md.append('\n## 3. So sánh curriculum với scratch (tập kiểm tra)\n')
    md.append('Hiệu = curriculum trừ scratch, đơn vị điểm phần trăm. Welch: hai mẫu độc lập. Ghép cặp: theo cùng seed. '
              'Mỗi nhánh chỉ có tối đa 4 seed nên các p-value có công suất thấp và không hiệu chỉnh đa so sánh.\n')
    comp, rows = {}, []
    for k, lab, u in METRICS[:5]:
        c = compare(by['curriculum'], by['scratch'], k)
        comp[k] = c
        if c:
            rows.append([lab, f"{c['diff']:+.2f}", f"{c['welch_p']:.3f}",
                         f"{c['paired_diff']:+.2f}" if 'paired_p' in c else '-',
                         f"{c['paired_p']:.3f}" if 'paired_p' in c else '-'])
    md.append(table(['Độ đo', 'Hiệu trung bình', 'p Welch', 'Hiệu ghép cặp', 'p ghép cặp'], rows) if rows else 'Chưa đủ lượt để so sánh.')

    md.append('\n## 4. Theo từng lớp (tập kiểm tra, trung bình ± độ lệch chuẩn theo seed, %)\n')
    cls_rows = []
    for c in class_names or []:
        row = [c]
        for arm in ARMS:
            for k in ('recall', 'precision', 'f1'):
                row.append(fmt([x[k] for x in per_class if x['arm'] == arm and x['class'] == c]))
        cls_rows.append(row)
    md.append(table(['Lớp'] + [f'{arm} {k}' for arm in ARMS for k in ('recall', 'precision', 'F1')], cls_rows) if cls_rows else 'Chưa có.')

    md.append('\n## 5. Lớp có F1 thấp nhất trong từng lượt\n')
    low = []
    for r in runs:
        w = min((x for x in per_class if x['arm'] == r['arm'] and x['seed'] == r['seed']), key=lambda x: x['f1'])
        low.append([r['arm'], r['seed'], w['class'], f"{w['f1']:.2f}", f"{w['recall']:.2f}", f"{w['precision']:.2f}"])
    md.append(table(['Nhánh', 'Seed', 'Lớp', 'F1 (%)', 'Recall (%)', 'Precision (%)'], low) if low else 'Chưa có.')

    md.append('\n## 6. Tập validation (tham khảo, dùng để chọn checkpoint)\n')
    md.append(table(['Độ đo'] + [f'{arm} (n={len(by[arm])})' for arm in ARMS],
                    [[f'{lab} ({u})'] + [fmt([r[k] for r in by[arm]]) for arm in ARMS] for k, lab, u in VAL_METRICS]))
    if runs:
        md.append(f"\nSố tham số: {runs[0]['params']:,} (float32, {runs[0]['model_size_mb']:.2f} MB, khớp giữa các lượt: "
                  f"{len({r['params'] for r in runs}) == 1}).")

    (a.out / 'summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    summary = {'n_test': n_test, 'missing': missing, 'runs': runs, 'per_class': per_class, 'comparison': comp,
               'mean_sd': {arm: {k: dict(zip(('mean', 'sd'), mean_sd([r[k] for r in by[arm]]))) for k, _, _ in METRICS}
                           for arm in ARMS if by[arm]}}
    (a.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'wrote {a.out} ({len(runs)} runs, missing: {missing or "none"})')


if __name__ == '__main__':
    main()
