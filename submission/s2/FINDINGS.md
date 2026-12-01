# Phân tích kết quả S2 · Cụm worker trên laptop

Bằng chứng đo nằm tại [results/s2/](../../results/s2/), tổng hợp trong [results/s2.json](../../results/s2.json). Dự đoán ban đầu cho `n_workers = 8` được lưu và commit ở commit `48894e6` ([predictions.yaml](predictions.yaml)) **trước khi chạy matrix**, và giữ nguyên không chỉnh sửa sau khi đo.

## 1. So sánh dự đoán và số đo thực tế (`n_workers = 8`)

Nguồn số liệu: [results/s2/matrix.json](../../results/s2/matrix.json) (commit `253de86` sau khi sửa guard `if __name__ == "__main__":` trong `lab/s2/demo_spawn.py`, thay `lambda` bằng top-level `_call_star` + `functools.partial` trong `run_processes`, và viết `run_async` dùng `asyncio.Semaphore(n)` + `asyncio.gather`).

| Workload | Bản chất | Mode | Dự đoán | Thực đo | Thời gian (s) | Nhận xét |
|---|---|---|---:|---:|---:|---|
| **W1** (`route_cost`) | CPU Python thuần | `sequential` | 1.0× | 1.00× | 1.95 | Mốc |
| | | `threads` | 1.0× | **1.07×** | 1.81 | Khớp — GIL khóa bytecode Python |
| | | `processes` | 5.5× | **2.03×** | 0.96 | **Đoán cao hơn thực tế** |
| | | `async` | 1.0× | **0.98×** | 1.98 | Khớp — đơn luồng, không có `await` IO |
| **W2** (`checksum`) | C (`sha256` 160 MB) | `sequential` | 1.0× | 1.00× | 1.51 | Mốc |
| | | `threads` | 5.0× | **4.93×** | 0.31 | Rất sát — OpenSSL C nhả GIL |
| | | `processes` | 4.5× | **1.84×** | 0.82 | **Đoán cao hơn thực tế** |
| | | `async` | 1.0× | **1.03×** | 1.47 | Khớp — blocking event loop |
| **W3** (`remote_call`) | IO HTTP 60 ms | `sequential` | 1.0× | 1.00× | 7.21 | Mốc |
| | | `threads` | 7.5× | **8.12×** | 0.89 | Khớp — nhả GIL khi chờ socket |
| | | `processes` | 4.0× | **4.84×** | 1.49 | Khá sát — nhanh hơn dự đoán nhẹ |
| | | `async` | 7.8× | **7.73×** | 0.93 | Gần như chính xác tuyệt đối |

### Giải thích các ô đoán sai
- **`w1/processes` (đoán 5.5× vs đo 2.03×) và `w2/processes` (đoán 4.5× vs đo 1.84×):** Mình đã đánh giá thấp chi phí khởi tạo `spawn` trên Windows cho 8 tiến trình Python mới. Để chạy `w2`, phần tính thực tế với 8 core chỉ mất khoảng `~0.25–0.30s` (như `w2/threads` đạt `0.31s`), nhưng `ProcessPoolExecutor(8)` tốn thêm khoảng **`0.55–0.65s` cố định** để spawn 8 interpreter Python và import module trước khi làm việc. Khi tổng công việc tuần tự ngắn (`1.51s` và `1.95s`), chi phí khởi tạo này chặn trần speed-up xuống quanh `~2×`.
- **`w3/processes` (đoán 4.0× vs đo 4.84×):** Vì bài IO tuần tự dài hơn (`7.21s`), chi phí `~0.60s` spawn được phân bổ trên nền thời gian lớn hơn (`0.89s IO + 0.60s spawn ≈ 1.49s → 7.21 / 1.49 = 4.84×`), nên thực tế cao hơn dự đoán một chút.
- **`w3/threads` (`8.12×` > `8×`):** Sai số nhẹ vượt 8× do jitter độ trễ của server HTTP cục bộ giữa lần chạy tuần tự (`7.21s`) và lần chạy threads (`0.89s`).

## 2. Đường cong scaling W1 và định luật Amdahl

Nguồn số liệu: [results/s2/scale_w1_processes.json](../../results/s2/scale_w1_processes.json).

| Số process `n` | Thời gian (s) | Speed-up `S(n)` | Hiệu suất `S(n)/n` | `s` suy từ `1/S = s + (1-s)/n` |
|---:|---:|---:|---:|---:|
| 1 | 2.22 | 1.00× | 100% | — |
| 2 | 1.41 | 1.58× | 79% | 0.27 |
| 4 | 1.09 | 2.04× | 51% | 0.32 |
| 8 | 1.14 | 1.95× | 24% | 0.44 |

- **Hệ số Amdahl `s`:** Fit bình phương tối thiểu theo $S(n) = \frac{1}{s + (1-s)/n}$ trên 4 điểm đo cho **$s \approx 0.38$** (tức khoảng 38% thời gian tương đương phần không song song được, trần speed-up lý thuyết $1/s \approx 2.6\times$).
- **Ý nghĩa thực tế:** Đáng chú ý là tại `n = 8` (`1.14s`) lại **chậm hơn `n = 4` (`1.09s`)**. Điều này cho thấy trên thực tế không chỉ có phần tuần tự cố định `s` như Amdahl cổ điển, mà còn có **overhead tăng theo `n`** (tạo thêm 4 tiến trình `spawn` mới, lịch biểu OS và contention trên laptop) vượt quá thời gian tính tiết kiệm được khi chỉ có 16 task nhỏ. Nếu dịch vụ dùng Python thuần để tiền xử lý, cần giữ **worker pool sống lâu (long-lived)** thay vì spawn theo từng batch ngắn, và giới hạn số process quanh mức hiệu quả (4 process thay vì 8).

## 3. Chia dữ liệu (`shard.py`) và so sánh hai policy autoscaler

### Bậc 5 — Chia dữ liệu ([results/s2/shard.json](../../results/s2/shard.json))
Hai lỗi ban đầu đã xử lý trong [lab/s2/shard.py](../../lab/s2/shard.py):
1. `shard_key` ban đầu chỉ lấy mã kho (`HCM`, `HN`, ...), mà `HCM` chiếm 45% tập kiện hàng nên gây lệch tải nặng → sửa thành dùng toàn bộ `parcel_id` duy nhất.
2. `shard_of` dùng `hash()` mặc định của Python vốn đổi salt ngẫu nhiên trên mỗi process `spawn`, làm các worker không thống nhất ai xử lý kiện nào → sửa thành `hashlib.blake2b` tất định.
- **Kết quả sau sửa:** `6000/6000` kiện xử lý đúng 1 lần, `duplicates = 0`, `missing = 0`, `imbalance = 1.03×` (đạt yêu cầu `≤ 1.25×`).

### Bậc 6 — So sánh Policy A (`cpu`) và Policy B (`queue`)

Chạy trên cùng tải của MSSV (`seed = 1855`, `T_cold = 0.23s` lấy từ [results/s1.json](../../results/s1.json)):

| Chỉ số (seed 1855, `T_cold = 0.23s`) | Policy A: `cpu` ([autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json)) | Policy B: `queue` ([autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json)) |
|---|---:|---:|
| `p95_wait_s` (SLO = 2.0s) | **133.0 s** | **2.0 s** |
| Tỷ lệ vi phạm SLO | 93.8% | **0.0%** |
| `worker_seconds` | 216 | 385 |
| `late_task_seconds` | 109,099 | **0** |
| **Tổng chi phí (`cost`)** | **22,035.8** | **385.0** (rẻ hơn **57.2×**) |
| Số lần đổi quy mô (`scale_changes`) | 0 | 7 |

- **Vì sao Policy A (`cpu`) thất bại hoàn toàn:** Công việc worker là IO-bound, nên dù hàng đợi đã dồn tới `1,109` tác vụ ở `t = 69s`, mức dùng CPU của worker vẫn kịch trần chỉ **`15%`** (thấp xa mục tiêu `60%` của HPA CPU). Kết quả là `policy_cpu` không scale-out lần nào (`scale_changes = 0`), để khách chờ tới 133 giây.
- **Cách `policy_queue` hoạt động và đánh đổi:** Trong [lab/s2/policy.py](../../lab/s2/policy.py), `policy_queue` ước lượng tốc độ đến từ bảo toàn hàng đợi $\hat{\lambda} = \text{running} + \Delta\text{waiting}/\Delta t$, dùng hai đường EMA (`lam_fast`, `lam_slow`) để nhận diện xu hướng tăng tải sớm theo `cold_s`, tính tổng số worker cần (`ready + starting`, tránh đếm thiếu lẫn đếm trùng worker đang khởi động) cho cả lưu lượng và xả hàng đợi, đồng thời giữ cửa sổ ổn định khi scale-down (không scale-down khi `waiting > 0`).
- **Đánh giá trên bộ seed công khai (`T_cold = 10s` và `40s`):** Khi chấm qua `python run.py grade`, chi phí của `policy_queue` đạt tỷ lệ `×0.68, ×0.85, ×0.98, ×0.85, ×0.71, ×0.82` so với policy tham chiếu (tất cả đều `< 1.00×`, vượt xa ngưỡng `≤ 1.25×` để đạt 8/8 điểm). Đánh đổi của `policy_queue` là tốn thêm `169 worker-seconds` (`385` vs `216`), đổi lại xóa sạch `109,099` task-giây trễ SLO và hạ `p95 wait` từ `133s` xuống đúng `2.0s`.
