#!/usr/bin/env python3
"""Chia lại VN-MangoLeaf theo nhóm ảnh gốc (không rò rỉ giữa train/val/test).

Quy tắc:
  - Ảnh gốc: Class_N.jpg với N < 700 (700 ảnh mỗi lớp).
  - Ảnh tăng cường có hậu tố (rotate/crop/blur/zoom): Class_N_<loại>_<k>.jpg, thuộc nhóm của ảnh gốc N nếu N < 700.
  - Ảnh tăng cường không hậu tố (Class_N.jpg với N >= 700) và ảnh có hậu tố sinh từ chúng không truy được ảnh gốc:
    loại khỏi tập dữ liệu mới.
  - Nhóm = ảnh gốc, hợp nhất theo (a) SHA-256 trùng nhau, (b) cặp ảnh gốc gần trùng (SIFT + RANSAC, inlier >= --near-dup-inliers).
  - Nhóm được gán nguyên vẹn vào một tập, phân tầng theo lớp, tỷ lệ 80:10:10 tính trên ảnh gốc.
  - Tập huấn luyện = ảnh gốc + ảnh tăng cường của các nhóm train. Tập val và test chỉ gồm ảnh gốc.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

SPLITS = ('train', 'val', 'test')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class UF:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--near-dup-pairs', type=Path, required=True)
    ap.add_argument('--near-dup-inliers', type=int, default=40)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--n-originals', type=int, default=700)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f'refusing to overwrite {args.out}')
    near = json.loads(args.near_dup_pairs.read_text(encoding='utf-8'))
    rng = random.Random(args.seed)
    manifest, dropped = [], []
    summary = {'classes': {}}
    group_split = {}
    staging = args.out.with_name(args.out.name + '.tmp')
    if staging.exists():
        shutil.rmtree(staging)
    for c in sorted(p.name for p in args.raw.iterdir() if p.is_dir()):
        names = sorted(os.listdir(args.raw / c))
        pat_o = re.compile(rf'^{re.escape(c)}_(\d+)\.jpg$')
        pat_d = re.compile(rf'^{re.escape(c)}_(\d+)_(rotate|crop|blur|zoom)_(\d+)\.jpg$')
        originals = {int(pat_o.match(f).group(1)): f for f in names if pat_o.match(f) and int(pat_o.match(f).group(1)) < args.n_originals}
        derived = {}
        for f in names:
            m = pat_d.match(f)
            if m and int(m.group(1)) in originals:
                derived[f] = (int(m.group(1)), m.group(2))
            elif m or (pat_o.match(f) and int(pat_o.match(f).group(1)) >= args.n_originals):
                dropped.append({'class_name': c, 'file': f, 'reason': 'augmented_source_unknown'})
            elif not pat_o.match(f):
                dropped.append({'class_name': c, 'file': f, 'reason': 'unparsed_name'})
        assert len(originals) == args.n_originals, (c, len(originals))
        digest = {f: sha256(args.raw / c / f) for f in list(originals.values()) + list(derived)}
        uf = UF(originals)
        by_hash = defaultdict(list)
        for n, f in originals.items():
            by_hash[digest[f]].append(n)
        for g in by_hash.values():
            for n in g[1:]:
                uf.union(g[0], n)
        id_of = {f: n for n, f in originals.items()}
        n_near = 0
        for a, b, _, inl in near.get(c, []):
            if inl >= args.near_dup_inliers and a in id_of and b in id_of:
                uf.union(id_of[a], id_of[b])
                n_near += 1
        for f, (n, _) in derived.items():  # byte-identical derived image ties two groups
            for n2 in by_hash.get(digest[f], []):
                uf.union(n, n2)
        groups = defaultdict(list)
        for n in originals:
            groups[uf.find(n)].append(n)
        total = len(originals)
        target = {'train': int(total * 0.8), 'val': int(total * 0.1)}
        target['test'] = total - target['train'] - target['val']
        count = dict.fromkeys(SPLITS, 0)
        order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), rng.random()))
        assign = {}
        for gid, members in order:
            size = len(members)
            fit = [s for s in SPLITS if count[s] + size <= target[s]]
            pool = fit or [min(SPLITS, key=lambda s: count[s] + size - target[s])]
            dest = max(pool, key=lambda s: (target[s] - count[s], -SPLITS.index(s)))
            assign[gid] = dest
            count[dest] += size
        assert count == target, (c, count, target)
        group_split.update({(c, gid): s for gid, s in assign.items()})
        size_hist = Counter(len(v) for v in groups.values())
        summary['classes'][c] = {'originals': total, 'groups': len(groups), 'group_size_histogram': dict(sorted(size_hist.items())),
                                 'near_dup_pairs_used': n_near, 'sha256_duplicate_original_files': sum(len(v) - 1 for v in by_hash.values())}
        for n, f in originals.items():
            split = assign[uf.find(n)]
            manifest.append({'class_name': c, 'split': split, 'role': 'original', 'file': f, 'source_id': n,
                             'group_id': f'{c}:{uf.find(n)}', 'transform': '', 'sha256': digest[f]})
        for f, (n, t) in derived.items():
            split = assign[uf.find(n)]
            if split == 'train':
                manifest.append({'class_name': c, 'split': 'train', 'role': 'augmented', 'file': f, 'source_id': n,
                                 'group_id': f'{c}:{uf.find(n)}', 'transform': t, 'sha256': digest[f]})
            else:
                dropped.append({'class_name': c, 'file': f, 'reason': f'augmented_of_{split}_source'})
    # copy
    for row in manifest:
        dst = staging / row['split'] / row['class_name']
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.raw / row['class_name'] / row['file'], dst / row['file'])
        assert sha256(dst / row['file']) == row['sha256']
    # checks
    by_group = defaultdict(set)
    sha_split = defaultdict(set)
    for r in manifest:
        by_group[r['group_id']].add(r['split'])
        sha_split[r['sha256']].add(r['split'])
    crossing = sum(len(s) > 1 for s in by_group.values())
    sha_cross = sum(len(s) > 1 for s in sha_split.values())
    assert crossing == 0 and sha_cross == 0, (crossing, sha_cross)
    counts = defaultdict(lambda: defaultdict(Counter))
    for r in manifest:
        counts[r['split']][r['class_name']][r['role']] += 1
    summary.update({
        'created_utc': datetime.now(timezone.utc).isoformat(), 'seed': args.seed,
        'near_dup_inlier_threshold': args.near_dup_inliers, 'script_sha256': sha256(Path(__file__)),
        'counts': {s: {c: dict(v) for c, v in counts[s].items()} for s in SPLITS},
        'totals': {s: sum(sum(v.values()) for v in counts[s].values()) for s in SPLITS},
        'dropped': dict(Counter(d['reason'] for d in dropped)),
        'groups_split_across_sets': crossing, 'sha256_shared_across_sets': sha_cross,
    })
    with (staging / 'split_manifest.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    with (staging / 'dropped_files.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(dropped[0]))
        w.writeheader()
        w.writerows(dropped)
    (staging / 'split_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(staging, args.out)
    print(json.dumps({k: summary[k] for k in ('totals', 'dropped', 'groups_split_across_sets', 'sha256_shared_across_sets')}, indent=2))
    for c, v in summary['classes'].items():
        print(c, v)


if __name__ == '__main__':
    main()
