# Bonus 1 · Tự cài GPU local & Verification Ladder (+1đ)

Thay vì dùng Colab/Kaggle, mình tự thiết lập môi trường GPU trực tiếp trên laptop Windows 11 có **NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)** và kiểm chứng lần lượt từ tầng phần cứng lên tầng ứng dụng theo 5 bước (verification ladder).

## Trạng thái ban đầu (trước khi cài PyTorch CUDA)

Khi mới tạo `.venv` với Python `3.12.10` và chạy `python run.py check env`:
- `driver`: `596.21 (NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB)`
- `torch`: `None` → `✗ PyTorch sees no CUDA/ROCm GPU.`

## Verification Ladder 5 tầng

### Tầng 1 — Phần cứng & Driver (`nvidia-smi`)
```powershell
nvidia-smi
```
Kết quả thực tế:
- `Driver Version: 596.21`, `CUDA Version: 13.2` (mức CUDA tối đa driver hỗ trợ)
- `GPU 0: NVIDIA GeForce RTX 3060 Laptop GPU (WDDM), 6144 MiB`

### Tầng 2 — Môi trường Python & gói nền
```powershell
python --version
# Python 3.12.10 (trong .venv)
python -m pip install -r requirements.txt
```
`requirements.txt` chỉ cài `numpy` và `PyYAML` (cho S2/S3), chưa có PyTorch.

### Tầng 3 — Cài PyTorch + torchvision bản CUDA 12.6
Do trên Windows nếu chạy `pip install torch` mặc định sẽ dễ tải nhầm bản CPU-only, mình chỉ định rõ index CUDA `cu126` (nhỏ hơn giới hạn `13.2` của driver `596.21` và tương thích tốt với các thư viện GPU khác như `onnxruntime-gpu`):
```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```
Phiên bản cài thành công: `torch 2.14.1+cu126`, CUDA runtime `12.6` (bundled trong wheel), cuDNN `91002`.

### Tầng 4 — Kiểm chứng PyTorch nhận GPU & thực thi phép tính thật trên CUDA
```powershell
python -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.version.cuda, '| cudnn:', torch.backends.cudnn.version(), '| avail:', torch.cuda.is_available(), '| gpu:', torch.cuda.get_device_name(0), '| cap:', torch.cuda.get_device_capability(0)); x=torch.randn(1024,1024,device='cuda'); torch.cuda.synchronize(); print('matmul ok:', (x@x).mean().item())"
```
Output:
```text
torch: 2.14.1+cu126 | cuda: 12.6 | cudnn: 91002 | avail: True | gpu: NVIDIA GeForce RTX 3060 Laptop GPU | cap: (8, 6)
matmul ok: 0.003759363666176796
```

### Tầng 5 — Kiểm chứng qua harness của Lab 17 & dữ liệu S1
```powershell
python run.py check env
python run.py check local
python run.py s1 data
```
Kết quả:
- `check env`: `✓ GPU visible to PyTorch: NVIDIA GeForce RTX 3060 Laptop GPU` → lưu [results/env.json](../../results/env.json).
- `check local`: `python 3.12.10 ✓`, `spawn pool ✓`, `local IO server ✓`, `matrix workers 8` → lưu [results/local.json](../../results/local.json).
- `s1 data`: gặp lỗi `ConnectionResetError [WinError 10054]` lúc bắt tay TLS với server `cave.cs.toronto.edu` (đích redirect 301 của `cs.toronto.edu`). Sau khi kiểm tra proxy (`ProxyEnable = 0`) và test kết nối bằng `curl.exe -ILv`, mình tải archive CIFAR-10 gốc bằng `curl.exe -L` vào `data/raw/cifar-10-python.tar.gz`, rồi chạy lại `python run.py s1 data` để `torchvision` tự kiểm MD5 và tạo `data/cifar10k.npz` (`34.0 MB`) mà không sửa file FROZEN `prepare_data.py`.
