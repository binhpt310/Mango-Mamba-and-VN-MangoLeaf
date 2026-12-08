# MobileNetV2 trên VN-MangoLeaf ở 224 × 224

Benchmark ngày 08/12/2026 trên `asus` (NVIDIA GB10, CUDA 13.0, PyTorch 2.13.0). MobileNetV2 dùng trọng số ImageNet-1K V2 của TorchVision và có 2.232.839 tham số sau khi thay đầu ra thành 7 lớp. Bốn seed dùng chung split 5.600/700/700 ảnh train, validation và test.

| Seed | Epoch đã chạy | Thời gian vòng train (giây) | Trung bình (giây/epoch) | Inference (ms/ảnh) | Inference (ảnh/giây) |
|---:|---:|---:|---:|---:|---:|
| 42 | 72 | 1.979,92 | 27,50 | 1,145 | 873,16 |
| 123 | 43 | 1.665,17 | 38,72 | 1,151 | 868,77 |
| 2024 | 43 | 1.664,13 | 38,70 | 1,150 | 869,28 |
| 3333 | 39 | 1.550,46 | 39,76 | 1,156 | 865,12 |
| **Trung bình ± độ lệch chuẩn mẫu** | | | **36,17 ± 5,80** | **1,151 ± 0,004** | **869,08 ± 3,29** |

Mỗi checkpoint được đo riêng với 100 lượt khởi động và 500 lượt forward, batch 1, đầu vào tổng hợp FP32 có sẵn trên GPU. Phép đo dùng CUDA events và đồng bộ sau mỗi forward. Số ảnh/giây của mỗi seed bằng 1.000 chia cho latency trung bình tính theo ms. Số đo chỉ bao gồm forward trên GPU. [Phương pháp benchmark của repo](../../code/measure_gpu_latency.py) · [2.000 mẫu đo](gpu_latency_samples_ms.csv)

Thời gian vòng train được ước tính từ mốc sửa đổi gốc trên ASUS của `args.yaml` ngay trước epoch đầu đến `model_last_inference.pth` ngay sau epoch cuối. Khoảng này bao gồm train, validation và lưu checkpoint trong vòng lặp. Đánh giá test và tạo biểu đồ diễn ra sau đó. Bốn seed bắt đầu song song, seed 42 tiếp tục chạy sau khi ba seed kia đã dừng. Nếu tính trên toàn bộ 197 epoch thay vì cho bốn seed trọng số bằng nhau, trung bình là **34,82 giây/epoch**. [Mốc thời gian và cách tính](timing_summary.json)

Mỗi thư mục `seed_*` có cấu hình, log, kết quả test và checkpoint inference đã dùng để đo. [Kết quả huấn luyện gốc](training_summary.json) · [SHA-256 của split và trọng số khởi tạo](input_sha256.txt)

App Android 0.5.0 dùng checkpoint MobileNetV2 seed 2024 ở epoch 23. Benchmark trên Redmi Note 11S dùng cùng 700 ảnh test cho MobileNetV2 224 × 224 và MangoMamba 320 × 320. [Kết quả Android](android_redmi_note_11s/summary.json) · [Mẫu đo MobileNetV2](android_redmi_note_11s/mobilenet_v2.csv) · [Mẫu đo MangoMamba](android_redmi_note_11s/mango_mamba.csv)

Bản 0.5.1 thêm LayerCAM 14 × 14 cho MobileNetV2. Trong 14 ảnh test được đánh dấu vùng đốm sơ bộ, điểm nóng nhất nằm trong vùng đánh dấu ở 11 ảnh với LayerCAM và 9 ảnh với CAM 7 × 7. [Ảnh đối chiếu](android_redmi_note_11s/cam_0.5.1/comparison.png) · [Kết quả từng ảnh](android_redmi_note_11s/cam_0.5.1/comparison.json)
