#!/usr/bin/env python3
"""Tìm cặp ảnh gốc gần trùng nhau (cùng một lá) trong mỗi lớp của VN-MangoLeaf bằng SIFT + RANSAC.

Đầu ra: work/near_dup_pairs.json = {class: [[nameA, nameB, good, inliers], ...]} cho các cặp có inlier >= MIN_INL.
"""
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
RAW = Path('/home/admincsc/workspace/binh/reproduce_mm/raw/vn_mangoleaf')
OUT = Path('/home/admincsc/workspace/binh/reproduce_mm/run_20261220/work')
PLAIN = re.compile(r'^(?P<c>.+?)_(?P<n>\d+)\.jpg$')
MIN_INL = 20
FEAT = {}
NAMES = {}
sift = None


def init():
    global sift
    sift = cv2.SIFT_create(nfeatures=500)


def feats(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    kp, des = sift.detectAndCompute(img, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    return pts, des


def row(args):
    c, i = args
    names = NAMES[c]
    pi, di = FEAT[c][i]
    out = []
    if di is None or len(di) < 8:
        return out
    bf = cv2.BFMatcher(cv2.NORM_L2)
    for j in range(i + 1, len(names)):
        pj, dj = FEAT[c][j]
        if dj is None or len(dj) < 8:
            continue
        good = [m for m, n in bf.knnMatch(di, dj, k=2) if m.distance < 0.8 * n.distance]
        if len(good) < MIN_INL:
            continue
        a = np.float32([pi[m.queryIdx] for m in good])
        b = np.float32([pj[m.trainIdx] for m in good])
        _, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        n_inl = int(inl.sum()) if inl is not None else 0
        if n_inl >= MIN_INL:
            out.append((names[i], names[j], len(good), n_inl))
    return out


def main():
    init()
    classes = sorted(p.name for p in RAW.iterdir() if p.is_dir())
    for c in classes:
        pat = re.compile(rf'^{re.escape(c)}_(\d+)\.jpg$')
        names = sorted((f for f in os.listdir(RAW / c) if pat.match(f) and int(pat.match(f).group(1)) < 700), key=lambda f: int(pat.match(f).group(1)))
        NAMES[c] = names
        FEAT[c] = [feats(RAW / c / f) for f in names]
        print('features', c, len(names), flush=True)
    tasks = [(c, i) for c in classes for i in range(len(NAMES[c]))]
    result = {c: [] for c in classes}
    with Pool(18, initializer=init) as pool:
        for k, res in enumerate(pool.imap_unordered(row, tasks, chunksize=4), 1):
            for a, b, g, n in res:
                result[a.rsplit('_', 1)[0]].append([a, b, g, n])
            if k % 700 == 0:
                print('rows', k, '/', len(tasks), flush=True)
    (OUT / 'near_dup_pairs.json').write_text(json.dumps(result), encoding='utf-8')
    print({c: len(v) for c, v in result.items()})


if __name__ == '__main__':
    main()
