# Bonus 2a · Dựng môi trường inference YOLOX-tiny tái lập được (+2đ)

- **Script chạy:** [submission/yolox/bench_yolox.py](bench_yolox.py)
- **Kết quả lưu:** [results/yolox/bench_yolox.json](../../results/yolox/bench_yolox.json)
- **Môi trường thực tế:** Windows 11, Python `3.12.10` (`.venv`), `torch 2.14.1+cu126`, CUDA runtime `12.6`, cuDNN `91002`, GPU `NVIDIA GeForce RTX 3060 Laptop GPU` (6 GB VRAM), `onnxruntime-gpu 1.22.0`.

## 1. Nguồn upstream & vị trí file (không commit weights lớn)

- **Source YOLOX (tag `0.3.0`):** `https://github.com/Megvii-BaseDetection/YOLOX.git` → clone vào `data/yolox/YOLOX/` (bao gồm ảnh mẫu `data/yolox/YOLOX/assets/dog.jpg`).
- **Weights YOLOX-tiny (release `0.1.1rc0`, ~41 MB):** `https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth` → lưu tại `data/yolox/yolox_tiny.pth`.
- Toàn bộ `data/` nằm trong `.gitignore` nên không đưa checkpoint nặng lên repo.

## 2. Các bước cài đặt tái lập được (từ root repo, trong `.venv`)

Không chạy `pip install -e .` từ repo YOLOX cũ (vì `requirements.txt` của YOLOX 0.3.0 kéo theo nhiều gói training/C++ như `pycocotools` dễ lỗi build trên Python 3.12 Windows). Thay vào đó chỉ thêm `data/yolox/YOLOX` vào `sys.path` và cài các gói tối thiểu cho inference + ONNX GPU:

```powershell
mkdir data\yolox -Force | Out-Null
git clone --branch 0.3.0 --depth 1 https://github.com/Megvii-BaseDetection/YOLOX.git data\yolox\YOLOX
curl.exe -L --retry 5 --progress-bar -o data\yolox\yolox_tiny.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth
python -m pip install opencv-python loguru tabulate tqdm thop onnx onnxscript "onnxruntime-gpu==1.22.0"
python submission/yolox/bench_yolox.py
```

## 3. Các lỗi thực tế gặp phải khi dựng trên runtime hiện tại & cách xử lý

1. **Lỗi `ModuleNotFoundError: No module named 'thop'` khi import `yolox.utils`:**
   - *Nguyên nhân:* `yolox/utils/__init__.py` tự động import `model_utils.py`, mà file này có dòng `from thop import profile`.
   - *Cách sửa:* Cài thêm gói thuần Python nhẹ `thop` (`python -m pip install thop`, không cần trình biên dịch C++).
2. **Lỗi `ModuleNotFoundError: No module named 'pycocotools'` khi import `COCO_CLASSES`:**
   - *Nguyên nhân:* `from yolox.data.datasets import COCO_CLASSES` chạy qua `yolox/data/__init__.py` → `datasets/coco.py` → ép import `pycocotools.coco`, dù inference chỉ cần tuple 80 tên lớp COCO.
   - *Cách sửa:* Load trực tiếp file thuần Python `yolox/data/datasets/coco_classes.py` bằng `importlib.util.spec_from_file_location` trong `bench_yolox.py`, tránh hoàn toàn `pycocotools`.
3. **Thay đổi mặc định `torch.load(..., weights_only=True)` trên PyTorch 2.6+ (`2.14.1`):**
   - *Nguyên nhân:* Checkpoint `yolox_tiny.pth` (release `0.1.1rc0`) lưu cấu trúc dict cũ.
   - *Cách sửa:* Truyền rõ `weights_only=False` khi load checkpoint chính thức từ release YOLOX.
4. **Lỗi `onnxruntime-gpu 1.32.0` rơi về `CPUExecutionProvider` vì thiếu `cublasLt64_13.dll`:**
   - *Nguyên nhân:* `pip install onnxruntime-gpu` mặc định cài bản `1.32.0` yêu cầu **CUDA 13**, trong khi wheel PyTorch `2.14.1+cu126` đóng gói sẵn DLL **CUDA 12.6 + cuDNN 9** trong `.venv/Lib/site-packages/torch/lib`.
   - *Cách sửa:* Hạ về `onnxruntime-gpu==1.22.0` (build cho CUDA 12 + cuDNN 9) và thêm `torch/lib` vào `os.add_dll_directory` / `PATH` trước khi import `onnxruntime` → kích hoạt thành công `['CUDAExecutionProvider', 'CPUExecutionProvider']`.
5. **Xuất ONNX trên PyTorch 2.14:**
   - *Nguyên nhân:* `decode_outputs` trong `yolo_head.py` của YOLOX 0.3.0 dùng chuỗi `xin[0].type()` và gán slice in-place, không tương thích trực tiếp với `dynamo=True` mặc định mới.
   - *Cách sửa:* Truyền `dynamo=False` và `opset_version=17` trong `torch.onnx.export` → xuất thành công `data/yolox/yolox_tiny.onnx` (`20.29 MB`) với dynamic batch axis.

## 4. Xác minh inference trên `assets/dog.jpg`

Chạy thành công trên RTX 3060 (`conf >= 0.3`, `nms = 0.45`), phát hiện đúng 5 đối tượng:
- `bicycle` (score `0.887`, bbox `[124.3, 130.3, 560.6, 418.7]`)
- `car` (score `0.699`, bbox `[470.5, 81.3, 688.3, 169.4]`)
- `cat` (score `0.555`, bbox `[131.0, 218.0, 310.1, 540.5]`)
- `dog` (score `0.541`, bbox `[130.7, 216.7, 312.9, 541.3]`)
- `truck` (score `0.513`, bbox `[473.3, 79.5, 689.9, 168.6]`)
