#!/usr/bin/env python3
"""Huấn luyện VN-MangoLeaf trên phép chia theo nhóm ảnh gốc (data/vn_mangoleaf_grouped).

Ba cách khởi tạo, cùng siêu tham số với lượt chạy trong luận văn (code/run_curriculum.py):
  curriculum : nạp checkpoint giai đoạn 2 (Bộ dữ liệu kết hợp), huấn luyện tiếp trên VN-MangoLeaf
  direct     : nạp checkpoint giai đoạn 1 (MangoLeafBD), tinh chỉnh trực tiếp trên VN-MangoLeaf
  scratch    : khởi tạo ngẫu nhiên, huấn luyện riêng trên VN-MangoLeaf
Lượt đã xong (có training_results.json) được bỏ qua; lượt dở được nối tiếp từ last.pth.tar.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
import run_curriculum as rc  # noqa: E402

DATA = ROOT / 'data' / 'vn_mangoleaf_grouped'
OUT = ROOT / 'results'
INIT = ROOT / 'init_checkpoints'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=('curriculum', 'direct', 'scratch'), required=True)
    ap.add_argument('--seed', type=int, choices=rc.SEEDS, required=True)
    ap.add_argument('--patience', type=int, default=20)
    a = ap.parse_args()
    if a.arm == 'curriculum':
        name, ckpt = f'vn_grouped_curriculum_phase3_seed_{a.seed}', INIT / f'phase2_combined_seed_{a.seed}.pth.tar'
    elif a.arm == 'direct':
        name, ckpt = f'vn_grouped_direct_from_phase1_seed_{a.seed}', INIT / f'phase1_mangoleafbd_seed_{a.seed}.pth.tar'
    else:
        name, ckpt = f'vn_grouped_scratch_seed_{a.seed}', None
    rc.train(name, DATA, 7, OUT, a.seed, ckpt, patience=a.patience)


if __name__ == '__main__':
    main()
