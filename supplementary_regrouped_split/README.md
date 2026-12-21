# Nghiên cứu bổ sung: chia lại VN-MangoLeaf theo nhóm ảnh gốc, so sánh curriculum với huấn luyện từ đầu

Thư mục này bổ sung cho các kết quả chính trong [experiments/](../experiments/). Các kết quả đó dùng phép chia ngẫu nhiên 80:10:10 trên 7.000 ảnh VN-MangoLeaf, trong đó ảnh gốc và ảnh tăng cường sinh ra từ nó có thể nằm ở các tập khác nhau. Nghiên cứu bổ sung chia lại dữ liệu để không còn trường hợp đó, rồi huấn luyện lại hai cách khởi tạo trên cùng phép chia mới. Không file nào trong `experiments/` bị thay đổi.

| Mục | Nội dung |
|---|---|
| [1. Phép chia mới](#chia-moi) | Quy tắc, số lượng theo lớp và theo tập |
| [2. Minh chứng không rò rỉ](#minh-chung) | Kiểm tra tính lại từ file, so với phép chia cũ, giới hạn của kiểm tra |
| [3. Thiết lập huấn luyện](#thiet-lap) | Hai cách khởi tạo, siêu tham số, phần cứng, mã nguồn |
| [4. Kết quả](#ket-qua) | Bốn seed mỗi nhánh, độ đo trên tập kiểm tra 490 ảnh gốc |
| [5. Hạn chế](#han-che) | Điều kiện chưa cùng nhau và phạm vi kết luận |
| [6. Cấu trúc thư mục và tái lập](#tai-lap) | Vị trí file, lệnh chạy lại |

<a id="chia-moi"></a>

## 1. Phép chia mới theo nhóm ảnh gốc

Tên file VN-MangoLeaf cho biết nguồn của từng ảnh. `Lớp_N.jpg` với N nhỏ hơn 700 là 700 ảnh gốc của mỗi lớp. `Lớp_N_(rotate|crop|blur|zoom)_k.jpg` là ảnh tăng cường sinh từ ảnh gốc N. `Lớp_N.jpg` với N từ 700 trở lên là ảnh tăng cường không có hậu tố, tên file không cho biết ảnh gốc.

Quy tắc chia ([scripts/make_split.py](scripts/make_split.py), seed 42):

1. Mỗi ảnh gốc là một nút. Hai ảnh gốc cùng nhóm nếu có cùng SHA-256, hoặc là cặp gần trùng theo SIFT + RANSAC với ít nhất 100 inlier ([scripts/near_dups.py](scripts/near_dups.py), kết quả ở [split/near_dup_pairs.json](split/near_dup_pairs.json)). Nhóm là thành phần liên thông của đồ thị này.
2. Mỗi nhóm được gán nguyên vẹn vào một tập, phân tầng theo lớp, 560/70/70 ảnh gốc mỗi lớp cho train/val/test.
3. Tập huấn luyện gồm ảnh gốc của các nhóm train và ảnh tăng cường có hậu tố sinh từ chúng. Tập val và test chỉ gồm ảnh gốc.
4. Loại khỏi dữ liệu: 492 ảnh tăng cường không truy được ảnh gốc, 139 ảnh tăng cường của ảnh val, 168 ảnh tăng cường của ảnh test. Danh sách và lý do ở [split/dropped_files.csv](split/dropped_files.csv).

Ánh xạ từng ảnh sang tập, nhóm, ảnh gốc và SHA-256 nằm ở [split/split_manifest.csv](split/split_manifest.csv). Thống kê nhóm theo lớp nằm ở [split/split_summary.json](split/split_summary.json). Tổng: 7.000 ảnh = 5.221 train + 490 val + 490 test + 799 ảnh bị loại.

| Lớp | Train: ảnh gốc | Train: ảnh tăng cường | Train: tổng | Val | Test |
|---|---|---|---|---|---|
| Anthracnose | 560 | 161 | 721 | 70 | 70 |
| Dieback | 560 | 189 | 749 | 70 | 70 |
| Gall Midge | 560 | 0 | 560 | 70 | 70 |
| Healthy | 560 | 236 | 796 | 70 | 70 |
| Powdery Mildew | 560 | 230 | 790 | 70 | 70 |
| Red Rust | 560 | 241 | 801 | 70 | 70 |
| Sooty Mold | 560 | 244 | 804 | 70 | 70 |
| Tổng | 3920 | 1301 | 5221 | 490 | 490 |

Toàn bộ 300 ảnh tăng cường của lớp Gall Midge là ảnh không hậu tố nên bị loại, và tập train của lớp này chỉ có 560 ảnh gốc, ít hơn các lớp khác (721 đến 804 ảnh). Dieback có 36 ảnh gốc trùng byte với ảnh khác, Healthy có một nhóm 19 ảnh gốc gần trùng nhau, Powdery Mildew có 16 cặp gần trùng gộp thành nhóm 2 và 3 ảnh.

<a id="minh-chung"></a>

## 2. Minh chứng không rò rỉ

[scripts/audit_split.py](scripts/audit_split.py) tính lại các kiểm tra dưới đây từ file ảnh trên đĩa, không dựa vào manifest. Đầu ra đầy đủ ở [audit/split_audit.md](audit/split_audit.md) và [audit/split_audit.json](audit/split_audit.json).

| Kiểm tra trên phép chia mới | Kết quả |
|---|---|
| Số ảnh trên đĩa (train / val / test) | 5.221 / 490 / 490 |
| Danh sách file trên đĩa trùng `split_manifest.csv` | đúng |
| SHA-256 tính lại từ file khác với manifest | 0 |
| Nhóm ảnh gốc nằm ở nhiều hơn một tập | 0 |
| Mã ảnh gốc (lớp, N) nằm ở nhiều hơn một tập | 0 |
| SHA-256 trùng giữa các tập | 0 |
| Ảnh tăng cường trong val / test | 0 / 0 |
| SHA-256 trùng với MangoLeafBD (4.000 file) | 0 |
| SHA-256 trùng với Bộ dữ liệu kết hợp (40.000 file) | 0 |

Cặp ảnh gốc gần trùng theo SIFT + RANSAC, đếm theo số inlier tối thiểu:

| Số inlier tối thiểu | Số cặp | Cặp nằm ở hai tập khác nhau | Trong đó lớp Healthy |
|---|---|---|---|
| 100 | 35 | 0 | 0 |
| 70 | 136 | 17 | 16 |
| 50 | 401 | 84 | 81 |
| 40 | 847 | 209 | 177 |
| 30 | 1943 | 556 | 384 |
| 20 | 6459 | 1923 | 998 |

Chạy lại `make_split.py` với cùng seed và `near_dup_pairs.json` cho `split_manifest.csv` và `dropped_files.csv` trùng byte với bản đã dùng để huấn luyện.

Phép chia đã gộp mọi cặp có từ 100 inlier trở lên, nên không còn cặp nào nằm khác tập ở ngưỡng này. Các cặp dưới 100 inlier chưa được gộp vì phần lớn là khớp sai trên lá Healthy (nền trắng, kết cấu mịn); mở xem 8 cặp lớn nhất nằm khác tập ở ngưỡng 50 inlier thì có 7 cặp là lá khác nhau và 1 cặp Powdery Mildew (53 inlier) có thể là cùng một lá.

Phép chia cũ gán ngẫu nhiên cả 7.000 ảnh, chỉ loại trùng byte. Ghép từng ảnh có hậu tố và từng ảnh gốc về cùng một mã nguồn (lớp, N), số ảnh val/test có ảnh cùng nguồn nằm trong train như sau:

| Tập (phép chia cũ) | Số ảnh | Truy được nguồn | Không truy được | Có ảnh cùng nguồn trong train |
|---|---|---|---|---|
| val | 700 | 659 | 41 | 237 (33,9%) |
| test | 700 | 657 | 43 | 253 (36,1%) |

Số liệu này là cận dưới vì các ảnh không truy được nguồn chưa được tính. Phép chia cũ không có SHA-256 nào trùng giữa các tập, nên việc loại trùng byte không ngăn được loại rò rỉ này.

**Phạm vi của kết luận.** Phép chia mới bảo đảm không có ảnh gốc, ảnh tăng cường hoặc ảnh trùng byte nào xuyên qua các tập. Phép chia không loại trừ được: (1) các lá cùng một cây, khu vườn hoặc phiên chụp, vì dữ liệu không có siêu dữ liệu này; (2) bản thu nhỏ hoặc mã hóa lại của ảnh MangoLeafBD, vì chỉ so sánh theo byte; (3) cặp gần trùng dưới 100 inlier.

<a id="thiet-lap"></a>

## 3. Thiết lập huấn luyện

Hai nhánh huấn luyện trên cùng tập train 5.221 ảnh, chọn checkpoint theo validation loss thấp nhất, và đánh giá checkpoint đó trên tập test 490 ảnh gốc. Mỗi nhánh chạy bốn seed 42, 123, 2024, 3333.

| Nhánh | Khởi tạo | Thư mục kết quả |
|---|---|---|
| Curriculum | Checkpoint giai đoạn 2 (Bộ dữ liệu kết hợp) cùng seed, huấn luyện tiếp trên VN-MangoLeaf | `results/vn_grouped_curriculum_phase3_seed_S` |
| Scratch | Khởi tạo ngẫu nhiên, chỉ huấn luyện trên VN-MangoLeaf | `results/vn_grouped_scratch_seed_S` |

- Checkpoint khởi tạo của nhánh curriculum là `experiments/03_phase2_combined_320_seed_S/model_best.pth.tar`. SHA-256 ở [init_checkpoints/SHA256SUMS](init_checkpoints/SHA256SUMS).
- Siêu tham số giống nhau ở hai nhánh: ảnh 320 × 320, cửa sổ [8, 8, 5, 5], `--inter-window-mamba-stages 0`, 100 epoch, batch 64 và tích lũy gradient 4 bước, AdamW lr 5e-4, weight decay 0,01, lịch cosine với 5 epoch warm-up và lr tối thiểu 5e-6, label smoothing 0,01, drop path 0,01. Lệnh đầy đủ của từng lượt nằm trong `results/*/invocations.jsonl` và `args.yaml`.
- **Dừng sớm khác nhau giữa hai nhánh.** Nhánh scratch dùng patience 20 theo validation loss: seed 42, 123, 3333 dừng ở epoch 69, 87, 72, seed 2024 chạy đủ 100 epoch. Nhánh curriculum dùng patience 100, tức không dừng sớm, cả bốn seed chạy đủ 100 epoch. Xem mục 5.
- Phần cứng: một GPU NVIDIA GB10 dùng chung với các dịch vụ khác, PyTorch 2.13.0+cu130, timm 1.0.28. Các lượt chạy song song (2 lượt, rồi 4 lượt), nên thời gian huấn luyện trong log không dùng để so sánh tốc độ.
- Mã huấn luyện: `train_mango_mamba.py`, `mango_mamba.py` và `training_checkpoint.py` trùng byte với [code/](../code/). `run_curriculum.py` chỉ thêm tham số `patience` (mặc định 20, không đổi hành vi cũ), xem [scripts/patience_argument.patch](scripts/patience_argument.patch).

<a id="ket-qua"></a>

## 4. Kết quả

Tập test là 490 ảnh gốc (70 ảnh mỗi lớp), khác tập test 700 ảnh của các kết quả chính nên không so trực tiếp với các số ở [README chính](../README.md). Precision, Recall và F1 là trung bình macro trên 7 lớp (tập test cân bằng nên bằng trung bình weighted). Độ lệch chuẩn là độ lệch chuẩn mẫu giữa bốn seed. Số liệu tính từ `training_results.json` của từng lượt bằng [scripts/summarize_results.py](scripts/summarize_results.py); bản đầy đủ ở [summary/summary.md](summary/summary.md).

**Bảng 1. Kết quả từng lượt trên tập test 490 ảnh gốc.**

| Nhánh | Seed | Accuracy (%) | Precision macro (%) | Recall macro (%) | F1 macro (%) | Loss | Ảnh sai |
|---|---|---|---|---|---|---|---|
| curriculum | 42 | 98,37 | 98,40 | 98,37 | 98,37 | 0,0627 | 8/490 |
| curriculum | 123 | 97,96 | 98,05 | 97,96 | 97,98 | 0,0654 | 10/490 |
| curriculum | 2024 | 98,57 | 98,61 | 98,57 | 98,58 | 0,0572 | 7/490 |
| curriculum | 3333 | 97,96 | 98,11 | 97,96 | 97,97 | 0,0708 | 10/490 |
| scratch | 42 | 96,53 | 96,69 | 96,53 | 96,56 | 0,0904 | 17/490 |
| scratch | 123 | 98,16 | 98,19 | 98,16 | 98,17 | 0,0821 | 9/490 |
| scratch | 2024 | 98,57 | 98,63 | 98,57 | 98,58 | 0,0617 | 7/490 |
| scratch | 3333 | 98,16 | 98,23 | 98,16 | 98,18 | 0,0599 | 9/490 |

**Bảng 2. Trung bình ± độ lệch chuẩn theo nhánh (n = 4 seed).**

| Độ đo | Curriculum | Scratch |
|---|---|---|
| Accuracy (%) | 98,21 ± 0,31 | 97,86 ± 0,91 |
| Precision macro (%) | 98,29 ± 0,26 | 97,94 ± 0,85 |
| Recall macro (%) | 98,21 ± 0,31 | 97,86 ± 0,91 |
| F1 macro (%) | 98,22 ± 0,30 | 97,87 ± 0,89 |
| Loss | 0,0640 ± 0,0057 | 0,0735 ± 0,0151 |
| Số ảnh sai trên 490 ảnh | 8,75 ± 1,50 | 10,50 ± 4,43 |

**Bảng 3. Curriculum so với scratch (hiệu = curriculum trừ scratch, điểm phần trăm).**

| Độ đo | Hiệu trung bình | p Welch | p ghép cặp theo seed |
|---|---|---|---|
| Accuracy | +0,36 | 0,500 | 0,523 |
| Precision macro | +0,36 | 0,472 | 0,485 |
| Recall macro | +0,36 | 0,500 | 0,523 |
| F1 macro | +0,35 | 0,500 | 0,521 |

**Bảng 4. Độ đo theo lớp trên tập test (trung bình ± độ lệch chuẩn giữa bốn seed, %).**

| Lớp | Curriculum recall | Curriculum precision | Curriculum F1 | Scratch recall | Scratch precision | Scratch F1 |
|---|---|---|---|---|---|---|
| Anthracnose | 97,86 ± 1,43 | 91,97 ± 1,37 | 94,81 ± 0,68 | 96,07 ± 3,38 | 91,20 ± 3,19 | 93,57 ± 3,17 |
| Dieback | 100,00 ± 0,00 | 100,00 ± 0,00 | 100,00 ± 0,00 | 100,00 ± 0,00 | 100,00 ± 0,00 | 100,00 ± 0,00 |
| Gall Midge | 98,93 ± 1,37 | 100,00 ± 0,00 | 99,46 ± 0,69 | 97,50 ± 3,17 | 100,00 ± 0,00 | 98,71 ± 1,65 |
| Healthy | 100,00 ± 0,00 | 100,00 ± 0,00 | 100,00 ± 0,00 | 100,00 ± 0,00 | 100,00 ± 0,00 | 100,00 ± 0,00 |
| Powdery Mildew | 99,64 ± 0,71 | 98,62 ± 1,94 | 99,12 ± 0,88 | 98,93 ± 0,71 | 98,93 ± 0,71 | 98,93 ± 0,71 |
| Red Rust | 96,79 ± 2,14 | 99,29 ± 0,82 | 98,00 ± 0,72 | 97,50 ± 1,37 | 97,59 ± 2,97 | 97,51 ± 1,32 |
| Sooty Mold | 94,29 ± 1,65 | 98,18 ± 1,79 | 96,18 ± 0,69 | 95,00 ± 1,43 | 97,84 ± 1,82 | 96,38 ± 0,58 |

Nhận xét theo số liệu:

- Accuracy trung bình của curriculum là 98,21% và của scratch là 97,86%. Hiệu 0,36 điểm phần trăm có p = 0,500 (Welch) và 0,523 (ghép cặp), nên với bốn seed chưa đủ căn cứ để nói hai cách khởi tạo khác nhau về độ chính xác.
- Scratch seed 42 chỉ đạt 96,53%, thấp hơn hẳn ba seed còn lại. Ba seed đó có Accuracy trung bình 98,30%, gần với curriculum (98,21%). Số này chỉ cho thấy kết quả nhạy với một seed, không phải kết quả báo cáo.
- Curriculum có độ lệch chuẩn giữa các seed nhỏ hơn (Accuracy 0,31 so với 0,91) và khoảng min-max hẹp hơn (97,96 đến 98,57% so với 96,53 đến 98,57%).
- Dieback và Healthy đạt 100% ở mọi lượt. Anthracnose có F1 thấp nhất ở cả hai nhánh, với precision khoảng 91 đến 92%: một số ảnh của các lớp khác bị dự đoán thành Anthracnose. Ma trận nhầm lẫn của từng lượt nằm trong `results/*/confusion_matrix_test.png`; chưa có ma trận dạng số.
- Trên tập validation, Accuracy trung bình là 99,08% (curriculum) và 99,08% (scratch), xem [summary/summary.md](summary/summary.md). Khác biệt nhỏ ở tập test không xuất hiện ở tập validation.

<a id="han-che"></a>

## 5. Hạn chế

1. **Hai nhánh chưa cùng điều kiện dừng.** Curriculum chạy đủ 100 epoch, còn scratch seed 42, 123, 3333 dừng sớm theo patience 20. Một nhánh có nhiều epoch hơn có thể có lợi thế, nên Bảng 3 chưa phải so sánh cùng điều kiện.
2. **Nhánh curriculum đã được chạy lại.** Lần chạy đầu dùng patience 20 và dừng ở epoch 38 đến 57, cho Accuracy 97,81 ± 0,42% trên cùng tập test. Kết quả đó bị thay bằng lần chạy patience 100 sau khi xem kết quả. Nhánh scratch không được chạy lại tương ứng. Log và `training_results.json` của lần đầu giữ ở [results_superseded_patience20/](results_superseded_patience20/); trọng số đã xóa.
3. **Chỉ có bốn seed mỗi nhánh và một phép chia.** Dao động do chọn phép chia khác chưa được đo. Các p-value có công suất thấp và không hiệu chỉnh đa so sánh.
4. **Tập test nhỏ.** Mỗi lớp 70 ảnh, một ảnh sai làm Accuracy đổi khoảng 0,2 điểm phần trăm.
5. **Lớp Gall Midge ít dữ liệu train hơn các lớp khác** (560 so với 721 đến 804 ảnh) do không truy được nguồn của ảnh tăng cường. Ảnh hưởng của điều này đến kết quả theo lớp chưa được tách riêng.
6. **Không so sánh trực tiếp được với các kết quả chính** (tập test 700 ảnh của phép chia cũ) hoặc với bài báo.
7. Chưa đo latency, kích thước mô hình ngoài số tham số ghi trong `training_results.json` (5.824.035 tham số, 22,22 MB float32), và chưa kiểm tra tái lập từng bit giữa hai lần chạy cùng seed.

<a id="tai-lap"></a>

## 6. Cấu trúc thư mục và tái lập

| Đường dẫn | Nội dung |
|---|---|
| `split/` | Manifest, danh sách ảnh bị loại, thống kê nhóm, cặp gần trùng |
| `audit/` | Kết quả kiểm tra rò rỉ (phép chia mới và cũ) |
| `results/` | 8 lượt chạy: `args.yaml`, `invocations.jsonl`, `train.log`, `training_results.json`, ma trận nhầm lẫn, đường cong huấn luyện, Grad-CAM |
| `results_superseded_patience20/` | Lần chạy đầu của nhánh curriculum (patience 20), chỉ log và JSON |
| `summary/` | Bảng tổng hợp (`summary.md`, `runs.csv`, `per_class.csv`, `summary.json`) |
| `scripts/` | Chia dữ liệu, kiểm tra, huấn luyện, tổng hợp |
| `logs/` | Log chia dữ liệu và hàng đợi huấn luyện |
| `init_checkpoints/SHA256SUMS` | SHA-256 checkpoint khởi tạo (giai đoạn 1 và 2) |

Checkpoint `results/*/model_best.pth.tar` (khoảng 70 MB mỗi file) không được đưa lên Git; SHA-256 của chúng ở [results/checkpoints_sha256.txt](results/checkpoints_sha256.txt).

Chạy lại. Các script yêu cầu cấu trúc `ROOT/code`, `ROOT/data/vn_mangoleaf_grouped`, `ROOT/init_checkpoints`, `ROOT/results`. Nên dùng một thư mục làm việc mới để không ghi đè bằng chứng ở đây (nếu `results/` đã có `training_results.json`, lượt đó bị bỏ qua):

```
W=../regrouped_work
mkdir -p $W/code $W/init_checkpoints
cp -r scripts $W/ && cp code/run_curriculum.py $W/code/
cp ../code/train_mango_mamba.py ../code/mango_mamba.py ../code/training_checkpoint.py $W/code/
for s in 42 123 2024 3333; do
  cp ../experiments/03_phase2_combined_320_seed_$s/model_best.pth.tar $W/init_checkpoints/phase2_combined_seed_$s.pth.tar
done
cd $W
python scripts/make_split.py --raw <thư mục VN-MangoLeaf gốc> --out data/vn_mangoleaf_grouped     --near-dup-pairs ../supplementary_regrouped_split/split/near_dup_pairs.json --near-dup-inliers 100 --seed 42
python scripts/audit_split.py --old <thư mục chia cũ> --mangoleafbd <thư mục MangoLeafBD> --combined <thư mục dữ liệu kết hợp>     --pairs ../supplementary_regrouped_split/split/near_dup_pairs.json
python scripts/run_vn_resplit.py --arm scratch --seed 42                      # patience 20
python scripts/run_vn_resplit.py --arm curriculum --seed 42 --patience 100
python scripts/summarize_results.py
```

`code/run_curriculum.py` là bản đã thêm tham số `patience`. `near_dups.py` có đường dẫn cố cứng của máy huấn luyện (`RAW`, `OUT`); dùng sẵn `split/near_dup_pairs.json` hoặc sửa hai hằng số này. `run_all.sh` và `run_curriculum_p100.sh` gọi Python trong `../.venv-mango` của máy huấn luyện, cần đổi biến `PY`. Việc chia dữ liệu đã được chạy lại và cho manifest trùng byte; phần huấn luyện chưa được chạy lại từ một bản clone sạch.

Các lượt scratch trong báo cáo này được chạy bằng [scripts/run_all.sh](scripts/run_all.sh) (patience 20). Các lượt curriculum được chạy bằng [scripts/run_curriculum_p100.sh](scripts/run_curriculum_p100.sh); các lượt curriculum của `run_all.sh` là lần chạy đầu đã bị thay thế.
