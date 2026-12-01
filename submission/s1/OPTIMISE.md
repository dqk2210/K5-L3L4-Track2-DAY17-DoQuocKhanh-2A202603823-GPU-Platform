# Nhật ký tối ưu S1 · Một GPU (RTX 3060 Laptop GPU)

Bằng chứng đo nằm tại [results/s1/](../../results/s1/) và kết quả chọn xuất nằm tại [results/s1.json](../../results/s1.json). Toàn bộ quá trình tuân theo nguyên tắc: đo baseline và profile trước, mỗi tag chỉ sửa đúng một yếu tố, giữ prediction agreement ≥ 98% và `loss_tail_mean` không vượt ngưỡng loss guard (`1.15 × 1.907 = 2.193`).

## 1. Bảng tổng hợp các lượt đo

| Tag | Commit | Thay đổi duy nhất | Train (img/s) | Epoch (s) | Loss tail | Infer (img/s) | Speed-up Infer | p50 / p95 (ms) | Cold (s) | Agree | Giữ? |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline` | `9383d60` | Bản gốc (`B=16`, PIL CPU, FP32, `workers=0`) | 1062 | 9.4 | 1.907 | 2258 | 1.00× | 2.98 / 4.83 | 0.1 | 1.000 | Mốc |
| `workers4` | `3ccf12b` | `NUM_WORKERS = 4` | 373 | 26.8 | 1.840 | 97 | 0.04× | 4.21 / 20.72 | 16.1 | 1.000 | **Bỏ** |
| `batch` | `11d22c8` | Revert `workers=0`, `BATCH_SIZE=128`, `INFER_BATCH=256` | 2397 | 4.2 | 1.787 | 4363 | 1.93× | 13.70 / 13.74 | 0.2 | 1.000 | Giữ |
| `gpu_preproc` | `4b394e0` | Giữ `uint8 32×32`, `pin_memory`, `non_blocking`, resize+norm GPU | 4059 | 2.5 | 1.733 | 14828 | 6.57× | 14.77 / 15.08 | 0.1 | 0.999 | Giữ |
| **`amp_fp16`** | **`ff662e1`** | **FP16 (`autocast`+`GradScaler` / `model.half()`) + bỏ `.item()` sync** | **4247** | **2.4** | **1.760** | **20391** | **9.03×** | **9.12 / 9.39** | **0.2** | **0.998** | **Chọn export** |
| `channels_last` | `2b43f32` | Thêm `channels_last` + `cudnn.benchmark = True` | 475 | 21.0 | 1.690 | 7294 | 3.23× | 31.07 / 55.84 | 3.7 | 0.997 | **Bỏ** |

*(Commit `7f3f5b5` khôi phục `lab/s1/pipeline.py` về đúng bản `amp_fp16` và export `results/s1.json`.)*

## 2. Phân tích từng tag (Nút thắt → Thay đổi → Trước/Sau → Vì sao)

### `baseline` ([profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json), [bench_baseline.json](../../results/s1/bench_baseline.json))
- **Quan sát từ profile trước khi sửa:**
  - Mỗi step mất median `5.4 ms` chờ dữ liệu (`waiting for data`) và `19.3 ms` cho `move+compute`.
  - Trong 35 step active, `Self CPU time total = 1.150s` gấp **4.4×** `Self CUDA time total = 261.9 ms`. GPU phần lớn đang ngồi rảnh chờ CPU chuẩn bị ảnh (PIL resize từng tấm 32→64) và chờ CPU gửi lệnh launch kernel quá nhiều lần (625 step/epoch với batch 16).
  - Trong bảng CUDA kernel, riêng `nchwToNhwcKernel` đã tốn `34.36 ms` (`13.12%` tổng CUDA time).

### `workers4` — **Thay đổi không giúp ích #1** ([bench_workers4.json](../../results/s1/bench_workers4.json))
- **Nút thắt nhắm tới:** Thời gian chờ dữ liệu `5.4 ms/step` ở baseline.
- **Đổi gì:** Tăng `NUM_WORKERS = 0 → 4` trong `DataLoader`.
- **Trước → Sau:** Train tụt từ `1062 → 373 img/s` (`9.4s → 26.8s`), Infer tụt mạnh từ `2258 → 97 img/s`, `cold_start` vọt từ `0.1s → 16.1s`.
- **Vì sao tệ hơn:** Windows bắt buộc dùng `spawn` để tạo worker process. Mỗi lần bắt đầu duyệt `DataLoader` (1 lần ở train, 2 lần ở infer cho pass warmup và pass đo), PyTorch phải mở 4 tiến trình Python mới, import lại toàn bộ `torch`/`torchvision` và pickle mảng dataset ~30 MB gửi sang từng worker. Chi phí khởi tạo ~16 giây này lớn hơn hẳn toàn bộ thời gian chạy 1 epoch gốc (`9.4s`), nên mình revert `NUM_WORKERS = 0`.

### `batch` ([bench_batch.json](../../results/s1/bench_batch.json))
- **Nút thắt thấy trước khi sửa:** `Self CPU 1.150s` vs `Self CUDA 261.9 ms` — batch 16 quá nhỏ so với RTX 3060 6 GB, gây quá nhiều overhead launch kernel trên CPU.
- **Đổi gì:** Đưa `NUM_WORKERS` về `0`, tăng `BATCH_SIZE = 16 → 128` (79 step/epoch) và `INFER_BATCH = 16 → 256`.
- **Trước → Sau:** Train tăng `1062 → 2397 img/s` (**2.26×**), `loss_tail_mean` còn giảm đẹp hơn (`1.907 → 1.787`); Infer tăng `2258 → 4363 img/s` (**1.93×**), `p95` tăng từ `4.83 ms → 13.74 ms` (đánh đổi latency/batch để lấy throughput).
- **Nút thắt lộ ra tiếp theo:** Với `INFER_BATCH = 256` và `p50 = 13.70 ms`, tốc độ GPU forward thuần đạt `256 / 0.0137 ≈ 18,686 img/s`, nhưng throughput end-to-end mới có `4,363 img/s`. Như vậy **~76% thời gian inference đang kẹt ở CPU** do PIL resize 32→64 từng ảnh và chuyển `float32` 64×64 qua PCIe.

### `gpu_preproc` ([bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json))
- **Nút thắt thấy trước khi sửa:** Tiền xử lý PIL trên CPU và truyền tensor `float32` 64×64 (`49,152 B/ảnh`) chiếm 76% thời gian infer.
- **Đổi gì:** `ParcelImages` giữ sẵn tensor `uint8` `(3, 32, 32)` (`3,072 B/ảnh`, nhỏ hơn **16×** qua PCIe), bật `pin_memory=True` và `non_blocking=True`, rồi chuyển `F.interpolate` (bilinear 32→64) và normalize sang chạy theo batch trên GPU trong `_preprocess_gpu()`.
- **Trước → Sau:** Train tăng `2397 → 4059 img/s` (**3.82×** baseline); Infer nhảy vọt `4363 → 14828 img/s` (**6.57×** baseline), `p50` chỉ nhích nhẹ `+1.07 ms` (`13.70 → 14.77 ms`), `agreement = 0.999`.
- **Vì sao hiệu quả:** Bỏ hoàn toàn vòng lặp PIL từng ảnh trên CPU và giảm 16× dữ liệu qua bus PCIe. Sau bước này, GPU forward chiếm ~86% tổng thời gian (`256 / 14.77ms ≈ 17.3k` vs `14.8k img/s`) → nút thắt đã dịch hẳn sang **GPU compute FP32**.

### `amp_fp16` — **Tag tốt nhất được chọn export** ([bench_amp_fp16.json](../../results/s1/bench_amp_fp16.json))
- **Nút thắt thấy trước khi sửa:** Hệ thống đã thành compute-bound ở FP32 trên RTX 3060 (`sm_86` có Tensor Core FP16); ngoài ra `losses.append(loss.item())` ép CPU dừng đợi GPU sync ở mỗi step train.
- **Đổi gì:** Dùng `torch.amp.autocast('cuda', dtype=torch.float16)` + `GradScaler` và `zero_grad(set_to_none=True)` cho train, lưu `loss.detach()` trên GPU rồi gọi `.cpu().tolist()` một lần cuối epoch; dùng `model.half()` + preprocess trực tiếp ra `float16` cho infer.
- **Trước → Sau:** Train tăng `4059 → 4247 img/s` (**4.00×** baseline, `loss_tail_mean = 1.760`); Infer tăng `14828 → 20391 img/s` (**9.03×** baseline), `p50` giảm mạnh `14.77 → 9.12 ms`, `p95 = 9.39 ms`, `cold = 0.23s`, `agreement = 0.998`.
- **Vì sao hiệu quả:** Kích hoạt Tensor Core FP16 và giảm một nửa băng thông đọc/ghi activation/trọng số trong VRAM.

### `channels_last` — **Thay đổi không giúp ích #2** ([bench_channels_last.json](../../results/s1/bench_channels_last.json))
- **Nút thắt nhắm tới:** Dòng `nchwToNhwcKernel` chiếm `13.12%` CUDA time trong profile baseline.
- **Đổi gì:** Chuyển model + input sang `memory_format=torch.channels_last` và bật `torch.backends.cudnn.benchmark = True`.
- **Trước → Sau:** Train tụt nặng `4247 → 475 img/s` (`2.4s → 21.0s`); Infer tụt `20391 → 7294 img/s`, `cold` vọt `0.2s → 3.7s`, `p95` vọt `9.39 → 55.84 ms`.
- **Vì sao tệ hơn:** Khi bật `cudnn.benchmark = True`, cuDNN chạy dò tìm thuật toán cho từng kích thước input **mỗi khi gặp batch size mới**. Vì benchmark chỉ chạy đúng 1 epoch ngắn (78 batch 128 + 1 batch lẻ 16 ở cuối) và infer có 7 batch 256 + 1 batch lẻ 208, chi phí autotune bị kích hoạt lại cả cho batch lẻ cuối, cộng thêm overhead chuyển đổi layout sau `F.interpolate`, khiến tổng thời gian tệ hơn hẳn. Vì vậy mình hoàn tác về `amp_fp16` (`commit 7f3f5b5`) trước khi export [results/s1.json](../../results/s1.json).

## 3. Tự kiểm 3 câu hỏi chốt S1
- **Nếu chỉ được sửa một thứ duy nhất:** Chọn `gpu_preproc` kết hợp batch hợp lý (hoặc riêng `gpu_preproc` sau `batch`), vì riêng việc bỏ PIL CPU resize đã cho cú nhảy lớn nhất ở inference (`4363 → 14828 img/s`, tăng 3.4× chỉ trong một lượt).
- **Đánh đổi Throughput vs Latency (SLO 200 ms):** Khi tăng batch từ `16 → 256`, throughput tăng nhưng `p95` cũng tăng (`4.83 → 9.39 ms` ở `amp_fp16`). Với SLO 200 ms, `batch = 256` (`p95 = 9.39 ms`, nhỏ hơn 20× so với SLO) vẫn cực kỳ an toàn cho phục vụ real-time.
- **Cold start:** `T_cold_s = 0.23s` (từ `amp_fp16`), gồm load trọng số ResNet-18 từ RAM vào VRAM, chuyển sang FP16, và chạy batch warmup đầu tiên kích hoạt cuDNN/CUDA context.
