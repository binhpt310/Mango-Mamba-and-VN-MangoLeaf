# Kiểm tra rò rỉ dữ liệu của phép chia VN-MangoLeaf

## A. Phép chia mới (theo nhóm ảnh gốc)

| Kiểm tra | Kết quả |
|---|---|
| Số ảnh trên đĩa (train / val / test) | 5,221 / 490 / 490 |
| Danh sách file trên đĩa trùng manifest | True |
| Cặp (lớp, tên file) duy nhất | True |
| SHA-256 tính lại khác manifest | 0 |
| Nhóm ảnh gốc nằm ở nhiều hơn một tập | 0 |
| Mã ảnh gốc (lớp, N) nằm ở nhiều hơn một tập | 0 |
| SHA-256 trùng giữa các tập | 0 |
| Ảnh tăng cường trong val / test | 0 / 0 |
| Ảnh gốc theo tập (train / val / test) | 3920 / 490 / 490 |
| Ảnh tăng cường trong train | 1301 |
| Trùng byte với MangoLeafBD (4,000 file, 3,979 SHA-256 khác nhau) | 0 |
| Trùng byte với Bộ dữ liệu kết hợp (40,000 file, 29,917 SHA-256 khác nhau) | 0 |

Cặp ảnh gốc gần trùng (SIFT + RANSAC) giữa hai ảnh gốc bất kỳ cùng lớp, theo ngưỡng số inlier tối thiểu:

| Số inlier tối thiểu | Số cặp | Cặp nằm ở hai tập khác nhau | Trong đó lớp Healthy |
|---|---|---|---|
| 100 | 35 | 0 | 0 |
| 70 | 136 | 17 | 16 |
| 50 | 401 | 84 | 81 |
| 40 | 847 | 209 | 177 |
| 30 | 1943 | 556 | 384 |
| 20 | 6459 | 1923 | 998 |

Phép chia gộp các cặp có từ 100 inlier trở lên vào cùng một nhóm. Các cặp dưới ngưỡng này phần lớn là khớp sai trên lá Healthy (nền trắng, kết cấu mịn) nên không dùng làm căn cứ gộp nhóm.

## B. Phép chia cũ (ngẫu nhiên 80:10:10 trên 7.000 ảnh, chỉ loại trùng byte)

Mỗi ảnh có hậu tố (rotate, crop, blur, zoom) được gán về ảnh gốc theo tên file; ảnh tăng cường không hậu tố (chỉ số từ 700 trở lên) không truy được ảnh gốc.

| Tập | Số ảnh | Truy được ảnh gốc | Không truy được | Có ảnh cùng nguồn trong train |
|---|---|---|---|---|
| val | 700 | 659 | 41 | 237 (33.9% của tập) |
| test | 700 | 657 | 43 | 253 (36.1% của tập) |

SHA-256 trùng giữa các tập của phép chia cũ: 0.

