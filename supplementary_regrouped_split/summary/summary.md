# Tổng hợp độ đo VN-MangoLeaf (split theo nhóm ảnh gốc)

Tập kiểm tra: 490 ảnh gốc. Precision, Recall, F1 (macro) là trung bình không trọng số của 7 lớp; (weighted) là trung bình theo số mẫu mỗi lớp. Độ lệch chuẩn là độ lệch chuẩn mẫu trên các seed.

## 1. Từng lượt chạy (tập kiểm tra)

| Nhánh | Seed | Accuracy (%) | Precision macro (%) | Recall macro (%) | F1 macro (%) | Loss | Ảnh sai |
|---|---|---|---|---|---|---|---|
| curriculum | 42 | 98.37 | 98.40 | 98.37 | 98.37 | 0.0627 | 8/490 |
| curriculum | 123 | 97.96 | 98.05 | 97.96 | 97.98 | 0.0654 | 10/490 |
| curriculum | 2024 | 98.57 | 98.61 | 98.57 | 98.58 | 0.0572 | 7/490 |
| curriculum | 3333 | 97.96 | 98.11 | 97.96 | 97.97 | 0.0708 | 10/490 |
| scratch | 42 | 96.53 | 96.69 | 96.53 | 96.56 | 0.0904 | 17/490 |
| scratch | 123 | 98.16 | 98.19 | 98.16 | 98.17 | 0.0821 | 9/490 |
| scratch | 2024 | 98.57 | 98.63 | 98.57 | 98.58 | 0.0617 | 7/490 |
| scratch | 3333 | 98.16 | 98.23 | 98.16 | 98.18 | 0.0599 | 9/490 |

## 2. Trung bình ± độ lệch chuẩn theo nhánh (tập kiểm tra)

| Độ đo | curriculum (n=4) | scratch (n=4) | Min - Max curriculum | Min - Max scratch |
|---|---|---|---|---|
| Accuracy (%) | 98.21 ± 0.31 | 97.86 ± 0.91 | 97.96 - 98.57 | 96.53 - 98.57 |
| Precision (macro) (%) | 98.29 ± 0.26 | 97.94 ± 0.85 | 98.05 - 98.61 | 96.69 - 98.63 |
| Recall (macro) (%) | 98.21 ± 0.31 | 97.86 ± 0.91 | 97.96 - 98.57 | 96.53 - 98.57 |
| F1 (macro) (%) | 98.22 ± 0.30 | 97.87 ± 0.89 | 97.97 - 98.58 | 96.56 - 98.58 |
| F1 (weighted) (%) | 98.22 ± 0.30 | 97.87 ± 0.89 | 97.97 - 98.58 | 96.56 - 98.58 |
| Loss | 0.0640 ± 0.0057 | 0.0735 ± 0.0151 | 0.0572 - 0.0708 | 0.0599 - 0.0904 |
| Số ảnh sai (ảnh) | 8.75 ± 1.50 | 10.50 ± 4.43 | 7.00 - 10.00 | 7.00 - 17.00 |

## 3. So sánh curriculum với scratch (tập kiểm tra)

Hiệu = curriculum trừ scratch, đơn vị điểm phần trăm. Welch: hai mẫu độc lập. Ghép cặp: theo cùng seed. Mỗi nhánh chỉ có tối đa 4 seed nên các p-value có công suất thấp và không hiệu chỉnh đa so sánh.

| Độ đo | Hiệu trung bình | p Welch | Hiệu ghép cặp | p ghép cặp |
|---|---|---|---|---|
| Accuracy | +0.36 | 0.500 | +0.36 | 0.523 |
| Precision (macro) | +0.36 | 0.472 | +0.36 | 0.485 |
| Recall (macro) | +0.36 | 0.500 | +0.36 | 0.523 |
| F1 (macro) | +0.35 | 0.500 | +0.35 | 0.521 |
| F1 (weighted) | +0.35 | 0.500 | +0.35 | 0.521 |

## 4. Theo từng lớp (tập kiểm tra, trung bình ± độ lệch chuẩn theo seed, %)

| Lớp | curriculum recall | curriculum precision | curriculum F1 | scratch recall | scratch precision | scratch F1 |
|---|---|---|---|---|---|---|
| Anthracnose | 97.86 ± 1.43 | 91.97 ± 1.37 | 94.81 ± 0.68 | 96.07 ± 3.38 | 91.20 ± 3.19 | 93.57 ± 3.17 |
| Dieback | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Gall Midge | 98.93 ± 1.37 | 100.00 ± 0.00 | 99.46 ± 0.69 | 97.50 ± 3.17 | 100.00 ± 0.00 | 98.71 ± 1.65 |
| Healthy | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Powdery Mildew | 99.64 ± 0.71 | 98.62 ± 1.94 | 99.12 ± 0.88 | 98.93 ± 0.71 | 98.93 ± 0.71 | 98.93 ± 0.71 |
| Red Rust | 96.79 ± 2.14 | 99.29 ± 0.82 | 98.00 ± 0.72 | 97.50 ± 1.37 | 97.59 ± 2.97 | 97.51 ± 1.32 |
| Sooty Mold | 94.29 ± 1.65 | 98.18 ± 1.79 | 96.18 ± 0.69 | 95.00 ± 1.43 | 97.84 ± 1.82 | 96.38 ± 0.58 |

## 5. Lớp có F1 thấp nhất trong từng lượt

| Nhánh | Seed | Lớp | F1 (%) | Recall (%) | Precision (%) |
|---|---|---|---|---|---|
| curriculum | 42 | Anthracnose | 95.10 | 97.14 | 93.15 |
| curriculum | 123 | Anthracnose | 93.79 | 97.14 | 90.67 |
| curriculum | 2024 | Anthracnose | 95.10 | 97.14 | 93.15 |
| curriculum | 3333 | Anthracnose | 95.24 | 100.00 | 90.91 |
| scratch | 42 | Anthracnose | 88.89 | 91.43 | 86.49 |
| scratch | 123 | Anthracnose | 94.37 | 95.71 | 93.06 |
| scratch | 2024 | Anthracnose | 95.83 | 98.57 | 93.24 |
| scratch | 3333 | Anthracnose | 95.17 | 98.57 | 92.00 |

## 6. Tập validation (tham khảo, dùng để chọn checkpoint)

| Độ đo | curriculum (n=4) | scratch (n=4) |
|---|---|---|
| Accuracy (%) | 99.08 ± 0.51 | 99.08 ± 0.26 |
| F1 (weighted) (%) | 99.08 ± 0.52 | 99.08 ± 0.27 |

Số tham số: 5,824,035 (float32, 22.22 MB, khớp giữa các lượt: True).
