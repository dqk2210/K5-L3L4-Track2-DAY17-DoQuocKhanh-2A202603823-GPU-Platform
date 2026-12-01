# Bonus 2b & 2c · Tối ưu inference YOLOX-tiny & ONNX Runtime GPU (+4đ)

- **Script đo:** [submission/yolox/bench_yolox.py](bench_yolox.py) (áp dụng cùng phương pháp với `bench.py`: `warmup = 10`, `torch.cuda.synchronize()` trước và sau mỗi lượt, lấy median của `50` lượt đo).
- **Số liệu thô:** [results/yolox/bench_yolox.json](../../results/yolox/bench_yolox.json) (RTX 3060 Laptop GPU, input `416×416`, ảnh `assets/dog.jpg`).

## 1. Phần 2b (+2đ) — Tối ưu PyTorch (batch, fp16, `channels_last`) và vị trí nút thắt

| Cấu hình | Batch | GPU fwd median (ms) | GPU fwd (img/s) | Speed-up GPU | CPU Preproc (ms) | H2D (ms) | NMS (ms) | E2E median (ms) | E2E (img/s) | CPU Preproc % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pt_fp32_b1` (baseline) | 1 | 9.78 | 102.2 | 1.00× | 1.91 | 0.43 | 1.23 | 14.26 | 70.1 | 13.4% |
| `pt_fp32_b8` | 8 | 15.12 | 528.9 | 5.18× | 15.08 | 2.55 | 6.11 | 38.46 | 208.0 | 39.2% |
| `pt_fp32_b16` | 16 | 28.49 | 561.6 | 5.50× | 26.58 | 5.57 | 11.80 | 73.03 | 219.1 | 36.4% |
| `pt_fp16_b16` | 16 | 18.57 | 861.5 | 8.43× | 29.68 | 4.94 | 11.35 | 63.24 | 253.0 | 46.9% |
| **`pt_fp16_cl_b16`** | **16** | **15.71** | **1018.2** | **9.96×** | **30.20** | **5.09** | **11.49** | **61.76** | **259.1** | **48.9%** |

### Nhận xét về nút thắt
- **Tối ưu trên GPU rất hiệu quả:** Tăng batch `1 → 16` tăng tốc GPU `5.50×`, bật `fp16` (Tensor Core `sm_86`) tăng tiếp lên `8.43×`, và bật `channels_last` (NHWC, *không* bật `cudnn.benchmark` trên batch biến đổi như ở S1) tăng thêm **+18%** lên **`1018.2 img/s` (`9.96×` baseline)**.
- **Nút thắt thực tế đã chuyển hẳn sang CPU:** Ở cấu hình nhanh nhất `pt_fp16_cl_b16`, phần GPU forward chỉ còn `15.71 ms` (`25.4%`), trong khi **CPU letterbox preprocess (`30.20 ms`, 48.9%) + NMS (`11.49 ms`, 18.6%) chiếm tới 67.5% tổng thời gian End-to-End** (`61.76 ms`). Đó là lý do GPU nhanh hơn gần **10×** nhưng throughput E2E chỉ tăng **3.70×** (`70.1 → 259.1 img/s`). Muốn tăng E2E tiếp cần đẩy resize/letterbox lên GPU (giống bài học S1 `gpu_preproc`) hoặc pipeline đa tiến trình tiền xử lý song song với GPU.

## 2. Phần 2c (+2đ) — Export ONNX & đo trên ONNX Runtime GPU

- **File ONNX:** `data/yolox/yolox_tiny.onnx` (`20.29 MB`, `opset 17`, dynamic batch axis).
- **Runtime:** `onnxruntime-gpu 1.22.0`, active providers: `['CUDAExecutionProvider', 'CPUExecutionProvider']`.

| Runtime (FP32) | Batch | Median (ms) | p95 (ms) | Throughput (img/s) | So với PyTorch FP32 cùng batch |
|---|---:|---:|---:|---:|---|
| PyTorch FP32 (`pt_fp32_b1`) | 1 | 9.78 | 10.87 | 102.2 | Mốc |
| **ONNX Runtime GPU (`ort_cuda_fp32_b1`)** | **1** | **5.96** | **6.89** | **167.9** | **Nhanh hơn 1.64×** |
| PyTorch FP32 (`pt_fp32_b16`, tensor đã ở VRAM) | 16 | 28.49 | 29.09 | 561.6 | Mốc (on-device) |
| ONNX Runtime GPU (`ort_cuda_fp32_b16`, gồm H2D+D2H) | 16 | 38.65 | 41.24 | 413.9 | Đã gồm copy `33.2 MB` CPU↔GPU mỗi lượt của `sess.run` |

- **Giải thích chênh lệch tốc độ:** Ở `batch = 1`, Python kernel-launch overhead của PyTorch chiếm tỷ trọng lớn nên ONNX Runtime GPU (graph fusion trong C++) nhanh hơn hẳn (**`5.96 ms` vs `9.78 ms`, nhanh hơn 1.64×**). Ở `batch = 16`, gọi `sess.run` với numpy array phải copy `16 × 3 × 416 × 416 × 4 B ≈ 33.2 MB` từ RAM sang VRAM và copy output ngược về RAM ở mọi lượt (nếu dùng `ort.IOBinding` giữ tensor trên GPU sẽ loại bỏ phần copy này).

### Độ lệch output giữa ONNX Runtime GPU và PyTorch FP32 trên `dog.jpg`
- **Khớp đối tượng sau NMS:** Khớp tuyệt đối **5/5 box và đúng 100% nhãn lớp** (`bicycle`, `car`, `cat`, `dog`, `truck`).
- **Độ lệch tọa độ box phát hiện:** `max_px_diff = 0.10 px` (lệch tối đa 0.1 pixel trên ảnh gốc).
- **Độ lệch điểm tin cậy (score):** `max_score_diff = 0.0010` (0.1%).
- **Độ lệch trên toàn bộ tensor thô `(1, 3549, 85)`:** `mean_abs_diff = 1.94 × 10^-3`, `max_abs_diff = 3.43` (điểm lệch lớn nhất rơi vào tọa độ `w/h` sau hàm `exp()` của anchor nền có `obj_conf ≈ 0`, hoàn toàn không ảnh hưởng đến các đối tượng thật sau ngưỡng `conf >= 0.3`).
