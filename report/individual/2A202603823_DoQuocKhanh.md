# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Đỗ Quốc Khánh
- MSSV: `2A202603823`
- Lớp: K5 · Track 2 (dùng chung L3/L4)
- Email: 26ai.khanhdq2@vinuni.edu.vn
- Link repo bài nộp: https://github.com/dqk2210/K5-L3L4-Track2-DAY17-DoQuocKhanh-2A202603823-GPU-Platform
- Ngày học Day17 theo lịch lớp: Day17 · GĐ2 AI Infrastructure & GPU Platform
- Môi trường S1 và laptop S2: Laptop Windows 11, CPU 12 logical cores, Python `3.12.10` (`.venv`), GPU `NVIDIA GeForce RTX 3060 Laptop GPU` (6144 MiB VRAM, `sm_86`, Driver `596.21`, PyTorch `2.14.1+cu126`, CUDA `12.6`, cuDNN `91002`).
- Nguồn S1: **Số đo trên GPU thật tại máy cá nhân** (`valid: true` trong [results/s1.json](../../results/s1.json)), không dùng fixture dự phòng.

## 2. Tóm tắt cách làm

Mình thực hiện đầy đủ cả 5 checkpoint (CP1–CP5) và toàn bộ 4 hạng mục Bonus trên máy cá nhân có GPU RTX 3060:
1. **CP1 (+ Bonus 1):** Tự cài PyTorch CUDA 12.6 trên GPU local theo verification ladder 5 tầng, xác nhận `check env` và `check local` đều đạt, chuẩn bị `data/cifar10k.npz` (`34.0 MB`).
2. **CP2 (S1 — Một GPU):** Profile baseline trước khi sửa, sau đó tối ưu từng yếu tố một trên [lab/s1/pipeline.py](../../lab/s1/pipeline.py) qua 5 tag (`workers4`, `batch`, `gpu_preproc`, `amp_fp16`, `channels_last`), giữ lại 2 thay đổi không giúp ích để giải thích, rồi khôi phục bản tốt nhất `amp_fp16` đạt **4.00× train** (`4247 img/s`) và **9.03× inference** (`20391 img/s`, `p95 = 9.39 ms`, `T_cold = 0.23s`, `agreement = 0.998`).
3. **CP3–CP4 (S2 — Một cụm trên laptop):** Ghi và commit dự đoán cho `n_workers = 8` trước khi đo (`48894e6`), sửa `demo_spawn.py` và `executors.py` đạt 12/12 ô matrix, đo đường scaling W1 (fit Amdahl `s ≈ 0.38`), sửa 2 lỗi `shard.py` đạt `6000/6000` đúng 1 lần (`imbalance = 1.03×`), viết `policy_queue` hạ `p95 wait` từ `133s → 2s` và đánh bại policy tham chiếu trên cả 6/6 public seeds.
4. **CP5 (S3 — Thiết kế scale 100×):** Thiết kế hệ thống **Chatbot RAG tài liệu nội bộ (`InternalDocs-RAG`)** cho 5,000 nhân viên gồm 3 tầng (`rag-gateway`, `embed-rerank`, `llm-serving` Llama-3.1-8B FP16 trên L40S 48 GB), tính đầy đủ sizing, Little's Law, cold-start headroom, VRAM (weights + KV cache), chi phí, 3 failure modes và 3 file Kubernetes manifest (đạt **23/23** kiểm tra của `s3 check`).
5. **Bonus (+10đ):** Hoàn thành đủ 4 mục: GPU local verification ladder (+1), YOLOX-tiny setup + tối ưu + ONNX Runtime GPU (+6), `torch.distributed` gloo all-reduce vs công thức ring (+2), và Ray local viết lại bậc 5 shard (+1).

## 3. Kết quả và bằng chứng

### S1 — GPU
- Phân tích stack & câu hỏi tương thích: [STACK.md](../../submission/s1/STACK.md)
- Nhật ký tối ưu từng tag: [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Kết quả môi trường & export: [results/env.json](../../results/env.json), [results/s1.json](../../results/s1.json)
- Raw benchmark & profile: [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json), [bench_baseline.json](../../results/s1/bench_baseline.json) (`9383d60`), [bench_workers4.json](../../results/s1/bench_workers4.json) (`3ccf12b` — không giúp ích #1), [bench_batch.json](../../results/s1/bench_batch.json) (`11d22c8`), [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json) (`4b394e0`), [bench_amp_fp16.json](../../results/s1/bench_amp_fp16.json) (`ff662e1` — chọn export tại `7f3f5b5`), [bench_channels_last.json](../../results/s1/bench_channels_last.json) (`2b43f32` — không giúp ích #2).
- **Bonus 1 (+1đ):** [LOCAL_GPU_SETUP.md](../../submission/s1/LOCAL_GPU_SETUP.md)

### S2 — Cụm worker
- Dự đoán trước khi đo (commit `48894e6`): [predictions.yaml](../../submission/s2/predictions.yaml)
- Phân tích kết quả (12 ô matrix, Amdahl `s ≈ 0.38`, shard & so sánh policy): [FINDINGS.md](../../submission/s2/FINDINGS.md)
- Bằng chứng số đo: [results/local.json](../../results/local.json), [results/s2.json](../../results/s2.json), [matrix.json](../../results/s2/matrix.json), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), [shard.json](../../results/s2/shard.json), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json).
- **Bonus 3 (+2đ):** [bench_allreduce.py](../../submission/s2/bench_allreduce.py), [bonus_allreduce.json](../../results/s2/bonus_allreduce.json), [BONUS_ALLREDUCE.md](../../submission/s2/BONUS_ALLREDUCE.md)
- **Bonus 4 (+1đ):** [bench_ray_shard.py](../../submission/s2/bench_ray_shard.py), [bonus_ray_shard.json](../../results/s2/bonus_ray_shard.json), [BONUS_RAY_OR_314T.md](../../submission/s2/BONUS_RAY_OR_314T.md)

### S3 — Thiết kế scale (`InternalDocs-RAG`)
- Thông số kiểm tra tự động: [design.yaml](../../submission/s3/design.yaml) (`23/23` checks pass)
- Tài liệu thiết kế đủ 8 câu hỏi: [DESIGN.md](../../submission/s3/DESIGN.md)
- Kubernetes manifests (3 file):
  - [01-llm-serving.yaml](../../submission/s3/manifests/01-llm-serving.yaml)
  - [02-rag-gateway-and-embed.yaml](../../submission/s3/manifests/02-rag-gateway-and-embed.yaml)
  - [03-autoscaling-and-quota.yaml](../../submission/s3/manifests/03-autoscaling-and-quota.yaml)

### Bonus 2 — Thử thách YOLOX-tiny (+6đ)
- Hướng dẫn dựng môi trường & 5 lỗi thực tế: [SETUP-yolox.md](../../submission/yolox/SETUP-yolox.md)
- Phân tích tối ưu + nút thắt CPU/NMS + ONNX Runtime GPU: [OPTIMISE-yolox.md](../../submission/yolox/OPTIMISE-yolox.md)
- Script & số đo: [bench_yolox.py](../../submission/yolox/bench_yolox.py), [results/yolox/bench_yolox.json](../../results/yolox/bench_yolox.json)

## 4. Quyết định kỹ thuật

- **Loại bỏ `NUM_WORKERS=4` và `channels_last + cudnn.benchmark` trong S1:** Cả hai nghe có vẻ hợp lý về mặt lý thuyết nhưng đo thực tế đều làm chậm đi (`workers4` đẩy cold start lên `16.1s` do Windows `spawn`; `cudnn.benchmark` autotune lại ở batch lẻ cuối đẩy epoch lên `21.0s` và `p95` lên `55.84 ms`). Nhờ đo từng thay đổi và đối chiếu commit (`ff662e1`, `7f3f5b5`), mình chọn giữ đúng bộ tối ưu thực sự hiệu quả (`batch` + `gpu_preproc` + `amp_fp16`).
- **Dùng bảo toàn lưu lượng + dual-EMA trong `policy_queue` (S2):** Thay vì chỉ nhìn `waiting` tức thời (dễ trễ khi `T_cold = 40s`), ước lượng $\hat{\lambda} = \text{running} + \Delta\text{waiting}/\Delta t$ và phóng xu hướng tăng theo `cold_s` giúp khởi động worker trước khi hàng đợi phình lớn, đạt chi phí `0.68×–0.98×` so với policy tham chiếu trên tất cả các seed công khai.
- **Một con số tiêu biểu sẵn sàng bảo vệ trong vấn đáp:**
  - Con số: **`5` replica `L40S 48 GB`** cho tầng `llm-serving` trong [design.yaml](../../submission/s3/design.yaml).
  - Nguồn & công thức: $\lceil \lambda \cdot \text{share} / (X \cdot \rho) \rceil = \lceil 25 \times 0.8 / (6.0 \times 0.7) \rceil = \lceil 4.76 \rceil = 5$ replica (đơn vị: pod/GPU; với $\lambda = 25\text{ req/s}$, `share = 0.8` do 20% hit Redis semantic cache, $X = 6.0\text{ req/s/GPU}$, $\rho = 0.7$).
  - Tác động khi đổi đầu vào: Nếu Redis semantic cache hỏng (`share: 0.8 → 1.0`), tải vào LLM tăng lên `25 req/s`, số replica peak cần tăng ngay lên $\lceil 25 / 4.2 \rceil = 6$ GPU; hoặc nếu chuyển sang lượng tử hóa AWQ 4-bit giúp $X$ tăng lên `8 req/s`, số replica giảm xuống $\lceil 20 / 5.6 \rceil = 4$ GPU.

## 5. Khó khăn và cách xử lý

1. **Lỗi `ConnectionResetError [WinError 10054]` khi chạy `python run.py s1 data`:** Kiểm tra thấy không có proxy ẩn (`ProxyEnable = 0`), dùng `curl.exe -ILv` xác định `cs.toronto.edu` redirect 301 sang `cave.cs.toronto.edu`. Tải archive CIFAR-10 gốc bằng `curl.exe -L` vào `data/raw/cifar-10-python.tar.gz` rồi chạy lại `python run.py s1 data` để `torchvision` tự verify MD5 và tạo `data/cifar10k.npz` (`34.0 MB`) mà không động vào file FROZEN `prepare_data.py`.
2. **Lỗi ghi `trace_baseline.json` lần đầu chạy `s1 profile`:** File FROZEN `bench.py` xuất Chrome trace trước khi tạo thư mục `results/s1/`; ngay sau khi `write_json` tạo thư mục đó, chạy lại `python run.py s1 profile --tag baseline` thì xuất trace sạch không lỗi.
3. **Chuỗi lỗi tương thích khi chạy YOLOX 0.3.0 trên Python 3.12 + PyTorch 2.14:** Xử lý lần lượt 5 lỗi thực tế (`thop`, bypass `pycocotools` bằng `importlib`, `weights_only=False`, hạ `onnxruntime-gpu` từ `1.32.0` CUDA 13 về `1.22.0` CUDA 12 + gắn `torch/lib`, và `dynamo=False` khi export ONNX), ghi đầy đủ trong [SETUP-yolox.md](../../submission/yolox/SETUP-yolox.md).

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5 và Rubric:**
  - `python run.py s3 check`: **23/23 checks pass**.
  - `python run.py grade`: **67/67 điểm script ước tính** (`S1: 25/25`, `S2: 30/30`, `S3: 12/12`), **0 cảnh báo thay đổi file FROZEN**. *(Lưu ý: đây là điểm ước tính phần D công khai, ngưỡng GPU đang ở trạng thái chưa hiệu chuẩn; phần J 33 điểm, seed ẩn S2 và vấn đáp 2 phút do TA chấm.)*
  - **Bonus:** Đã có đủ script, JSON đo thực tế và bài phân tích cho cả 4 mục (+10đ).
- **Khai báo sử dụng công cụ AI:** Có sử dụng trợ lý AI trong quá trình làm bài để kiểm tra checklist yêu cầu, chẩn đoán lỗi môi trường/mạng (`WinError 10054`, lỗi import YOLOX, lỗi lệch CUDA 13/12 của ONNX Runtime), gợi ý tối ưu code và tổ chức tài liệu. Toàn bộ mã nguồn, phép đo GPU/CPU/Ray/Gloo/YOLOX đều được chạy trực tiếp và kiểm chứng trên máy cá nhân của mình.

## 7. Tài liệu tham khảo

- Repo đề bài Lab 17: https://github.com/VinUni-AI20k/K5-L3L4-Track2-Day17-GPU-Platform
- CIFAR-10 dataset (Krizhevsky, 2009): https://www.cs.toronto.edu/~kriz/cifar.html
- YOLOX repository (`0.3.0`) & weights `yolox_tiny.pth` (`0.1.1rc0`): https://github.com/Megvii-BaseDetection/YOLOX
- PyTorch AMP, `torch.distributed` (Gloo) và ONNX Runtime CUDA Execution Provider documentation.
