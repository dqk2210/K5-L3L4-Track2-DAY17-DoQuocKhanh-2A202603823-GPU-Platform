# GPU Stack trên máy cá nhân · S1

Dựa trên kết quả đo từ [results/env.json](../../results/env.json) và `nvidia-smi` trên laptop cá nhân (Windows 11, Python 3.12.10).

## 1. Chuỗi từ phần cứng đến framework

```text
[Phần cứng GPU]        NVIDIA GeForce RTX 3060 Laptop GPU · 6144 MiB VRAM · kiến trúc Ampere (compute capability sm_86 / [8, 6])
        │
[GPU Driver (OS)]      NVIDIA Driver 596.21 (WDDM, Windows 11) — hỗ trợ tối đa CUDA 13.2
        │
[CUDA Runtime]         CUDA 12.6 (được đóng gói sẵn trong wheel PyTorch +cu126, ≤ 13.2 nên tương thích ngược)
        │
[Thư viện tăng tốc]    cuDNN 91002 (cuDNN 9.10.2) + cuBLAS
        │
[Framework]            PyTorch 2.14.1+cu126 + torchvision (Python 3.12.10 trong .venv)
        │
[Ứng dụng]             lab/s1/pipeline.py (ResNet-18 train & inference)
```

- Vì driver hỗ trợ tới CUDA 13.2, còn wheel PyTorch dùng CUDA 12.6, nên PyTorch nhận GPU bình thường (`cuda_available: true`).
- Kiến trúc Ampere `sm_86` có Tensor Core thế hệ 3 hỗ trợ tăng tốc FP16 và BF16.

## 2. Trả lời 2 câu hỏi về tương thích stack

### Câu 1: Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi nằm ở tầng nào?
- **Lỗi gặp phải:** Khi gọi thao tác CUDA đầu tiên, PyTorch sẽ báo `RuntimeError: The NVIDIA driver on your system is too old` (từ mã lỗi gốc `cudaErrorInsufficientDriver` — *"CUDA driver version is insufficient for CUDA runtime version"*), hoặc `torch.cuda.is_available()` trả về `False` kèm cảnh báo driver quá cũ.
- **Vị trí tầng lỗi:** Nằm ở **ranh giới giữa CUDA Runtime (tầng user-space trong wheel PyTorch) và NVIDIA GPU Driver (tầng kernel/OS)**. CUDA Driver hỗ trợ tương thích ngược (driver mới chạy được runtime cũ hơn), không hỗ trợ tương thích xuôi (driver cũ không hiểu API/PTX của runtime mới hơn).

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của mình (`sm_86`) sẽ ra sao?
- **Kết quả:** Quá trình khởi chạy kernel sẽ thất bại với lỗi `RuntimeError: CUDA error: no kernel image is available for execution on the device`.
- **Vì sao:** `sm_90` là kiến trúc Hopper (H100), có tập lệnh SASS và tính năng phần cứng (như TMA, FP8 Tensor Core) mà GPU Ampere `sm_86` (RTX 3060) không có. Nếu binary không đóng gói kèm `sm_86` (hoặc PTX trung gian tương thích thấp hơn `compute_86` để driver JIT biên dịch lại), GPU sẽ không có mã máy nào chạy được.
