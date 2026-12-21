#!/usr/bin/env python3
"""Kiểm tra rò rỉ dữ liệu của phép chia VN-MangoLeaf, tính lại từ file trên đĩa.

Phần A (phép chia mới, theo nhóm ảnh gốc): số file, SHA-256 so với manifest, nhóm/nguồn/SHA trùng giữa các tập,
ảnh tăng cường trong val/test, trùng byte với MangoLeafBD và Bộ dữ liệu kết hợp, cặp gần trùng (SIFT) nằm khác tập.
Phần B (phép chia cũ, ngẫu nhiên 80:10:10 trên toàn bộ 7.000 ảnh): số ảnh val/test có ảnh cùng họ (cùng ảnh gốc) trong train.
Ghi ra audit/split_audit.json và audit/split_audit.md.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('train', 'val', 'test')
THRESHOLDS = (100, 70, 50, 40, 30, 20)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def hash_tree(folder):
    files = [p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() not in ('.csv', '.json')]
    return len(files), {sha256(p) for p in files}


def audit_new(new, refs, pairs_path):
    rows = list(csv.DictReader((new / 'split_manifest.csv').open(encoding='utf-8')))
    out = {'manifest_rows': len(rows)}
    disk = {s: Counter() for s in SPLITS}
    on_disk = set()
    for s in SPLITS:
        for p in (new / s).rglob('*'):
            if p.is_file():
                disk[s][p.parent.name] += 1
                on_disk.add((s, p.parent.name, p.name))
    out['files_on_disk'] = {s: sum(disk[s].values()) for s in SPLITS}
    out['files_on_disk_by_class'] = {s: dict(sorted(disk[s].items())) for s in SPLITS}
    in_manifest = {(r['split'], r['class_name'], r['file']) for r in rows}
    out['disk_equals_manifest'] = on_disk == in_manifest
    out['unique_class_file_pairs'] = len({(r['class_name'], r['file']) for r in rows}) == len(rows)
    mism = sum(sha256(new / r['split'] / r['class_name'] / r['file']) != r['sha256'] for r in rows)
    out['sha256_mismatch_with_manifest'] = mism
    group_split, source_split, sha_split = defaultdict(set), defaultdict(set), defaultdict(set)
    for r in rows:
        group_split[r['group_id']].add(r['split'])
        source_split[(r['class_name'], r['source_id'])].add(r['split'])
        sha_split[r['sha256']].add(r['split'])
    out['groups_spanning_splits'] = sum(len(v) > 1 for v in group_split.values())
    out['source_ids_spanning_splits'] = sum(len(v) > 1 for v in source_split.values())
    out['sha256_shared_across_splits'] = sum(len(v) > 1 for v in sha_split.values())
    out['augmented_rows_by_split'] = {s: sum(r['split'] == s and r['role'] == 'augmented' for r in rows) for s in SPLITS}
    out['originals_by_split'] = {s: sum(r['split'] == s and r['role'] == 'original' for r in rows) for s in SPLITS}
    mine = set(sha_split)
    out['byte_identical_to_reference'] = {}
    for name, folder in refs.items():
        n_files, ref = hash_tree(folder)
        out['byte_identical_to_reference'][name] = {'reference_files': n_files, 'reference_distinct_sha256': len(ref),
                                                    'shared_sha256': len(mine & ref)}
    # cặp gần trùng khác tập
    split_of = {(r['class_name'], r['file']): r['split'] for r in rows if r['role'] == 'original'}
    pairs = json.loads(pairs_path.read_text(encoding='utf-8'))
    near = {}
    for t in THRESHOLDS:
        total = straddle = healthy = 0
        for c, lst in pairs.items():
            for a, b, _, inl in lst:
                if inl >= t and (c, a) in split_of and (c, b) in split_of:
                    total += 1
                    if split_of[(c, a)] != split_of[(c, b)]:
                        straddle += 1
                        healthy += c == 'Healthy'
        near[str(t)] = {'pairs': total, 'straddling_splits': straddle, 'of_which_healthy': healthy}
    out['near_duplicate_pairs_by_min_inliers'] = near
    return out


def audit_old(old):
    rows = list(csv.DictReader((old / 'split_manifest.csv').open(encoding='utf-8')))
    pat_o = re.compile(r'^(?P<c>.+)_(?P<n>\d+)\.jpg$')
    pat_d = re.compile(r'^(?P<c>.+)_(?P<n>\d+)_(rotate|crop|blur|zoom)_(\d+)\.jpg$')
    fam_split = defaultdict(Counter)
    kind = {}
    for i, r in enumerate(rows):
        f = Path(r['source_path']).name
        m = pat_d.match(f)
        if m:
            key, k = (r['class_name'], int(m.group('n'))), 'suffixed_augmented'
        else:
            m = pat_o.match(f)
            if not m:
                key, k = None, 'unparsed'
            elif int(m.group('n')) < 700:
                key, k = (r['class_name'], int(m.group('n'))), 'original'
            else:
                key, k = None, 'augmented_unknown_source'
        kind[i] = (key, k)
        if key:
            fam_split[key][r['split']] += 1
    out = {'rows': len(rows), 'counts_by_split': dict(Counter(r['split'] for r in rows))}
    for s in ('val', 'test'):
        total = linked = unknown = leaked = 0
        for i, r in enumerate(rows):
            if r['split'] != s:
                continue
            total += 1
            key, k = kind[i]
            if key is None:
                unknown += 1
                continue
            linked += 1
            leaked += fam_split[key]['train'] > 0
        out[s] = {'images': total, 'traceable_to_an_original': linked, 'not_traceable_unsuffixed_augmented': unknown,
                  'with_same_source_image_in_train': leaked}
    sha_split = defaultdict(set)
    for r in rows:
        sha_split[r['sha256']].add(r['split'])
    out['sha256_shared_across_splits'] = sum(len(v) > 1 for v in sha_split.values())
    return out


def render(res):
    n, o = res['new_split'], res['old_split']
    md = ['# Kiểm tra rò rỉ dữ liệu của phép chia VN-MangoLeaf\n']
    md.append('## A. Phép chia mới (theo nhóm ảnh gốc)\n')
    md.append('| Kiểm tra | Kết quả |\n|---|---|')
    md.append(f"| Số ảnh trên đĩa (train / val / test) | {n['files_on_disk']['train']:,} / {n['files_on_disk']['val']} / {n['files_on_disk']['test']} |")
    md.append(f"| Danh sách file trên đĩa trùng manifest | {n['disk_equals_manifest']} |")
    md.append(f"| Cặp (lớp, tên file) duy nhất | {n['unique_class_file_pairs']} |")
    md.append(f"| SHA-256 tính lại khác manifest | {n['sha256_mismatch_with_manifest']} |")
    md.append(f"| Nhóm ảnh gốc nằm ở nhiều hơn một tập | {n['groups_spanning_splits']} |")
    md.append(f"| Mã ảnh gốc (lớp, N) nằm ở nhiều hơn một tập | {n['source_ids_spanning_splits']} |")
    md.append(f"| SHA-256 trùng giữa các tập | {n['sha256_shared_across_splits']} |")
    md.append(f"| Ảnh tăng cường trong val / test | {n['augmented_rows_by_split']['val']} / {n['augmented_rows_by_split']['test']} |")
    md.append(f"| Ảnh gốc theo tập (train / val / test) | {n['originals_by_split']['train']} / {n['originals_by_split']['val']} / {n['originals_by_split']['test']} |")
    md.append(f"| Ảnh tăng cường trong train | {n['augmented_rows_by_split']['train']} |")
    for name, v in n['byte_identical_to_reference'].items():
        md.append(f"| Trùng byte với {name} ({v['reference_files']:,} file, {v['reference_distinct_sha256']:,} SHA-256 khác nhau) | {v['shared_sha256']} |")
    md.append('\nCặp ảnh gốc gần trùng (SIFT + RANSAC) giữa hai ảnh gốc bất kỳ cùng lớp, theo ngưỡng số inlier tối thiểu:\n')
    md.append('| Số inlier tối thiểu | Số cặp | Cặp nằm ở hai tập khác nhau | Trong đó lớp Healthy |\n|---|---|---|---|')
    for t, v in n['near_duplicate_pairs_by_min_inliers'].items():
        md.append(f"| {t} | {v['pairs']} | {v['straddling_splits']} | {v['of_which_healthy']} |")
    md.append('\nPhép chia gộp các cặp có từ 100 inlier trở lên vào cùng một nhóm. Các cặp dưới ngưỡng này phần lớn là '
              'khớp sai trên lá Healthy (nền trắng, kết cấu mịn) nên không dùng làm căn cứ gộp nhóm.\n')
    md.append('## B. Phép chia cũ (ngẫu nhiên 80:10:10 trên 7.000 ảnh, chỉ loại trùng byte)\n')
    md.append('Mỗi ảnh có hậu tố (rotate, crop, blur, zoom) được gán về ảnh gốc theo tên file; ảnh tăng cường không hậu tố '
              '(chỉ số từ 700 trở lên) không truy được ảnh gốc.\n')
    md.append('| Tập | Số ảnh | Truy được ảnh gốc | Không truy được | Có ảnh cùng nguồn trong train |\n|---|---|---|---|---|')
    for s in ('val', 'test'):
        v = o[s]
        md.append(f"| {s} | {v['images']} | {v['traceable_to_an_original']} | {v['not_traceable_unsuffixed_augmented']} | "
                  f"{v['with_same_source_image_in_train']} ({100 * v['with_same_source_image_in_train'] / v['images']:.1f}% của tập) |")
    md.append(f"\nSHA-256 trùng giữa các tập của phép chia cũ: {o['sha256_shared_across_splits']}.\n")
    return '\n'.join(md) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--new', type=Path, default=ROOT / 'data/vn_mangoleaf_grouped')
    ap.add_argument('--old', type=Path, default=ROOT.parent / 'data/vn_mangoleaf')
    ap.add_argument('--mangoleafbd', type=Path, default=ROOT.parent / 'data/mangoleafBD')
    ap.add_argument('--combined', type=Path, default=ROOT.parent / 'data/combined_dataset')
    ap.add_argument('--pairs', type=Path, default=ROOT / 'work/near_dup_pairs.json')
    ap.add_argument('--out', type=Path, default=ROOT / 'audit')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = {'new_split': audit_new(a.new, {'MangoLeafBD': a.mangoleafbd, 'Bộ dữ liệu kết hợp': a.combined}, a.pairs),
           'old_split': audit_old(a.old)}
    (a.out / 'split_audit.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (a.out / 'split_audit.md').write_text(render(res), encoding='utf-8')
    print(render(res))


if __name__ == '__main__':
    main()
