"""Bonus 2 (+6 pts) · YOLOX-tiny setup verification, inference optimization, and ONNX Runtime GPU benchmark.

Covers all three parts of docs/yolox-challenge.md:
  (+2) Inference on assets/dog.jpg without `pip install -e .` (minimal runtime deps)
  (+2) Warmup + CUDA-sync + median benchmark for batch, fp16, channels_last + CPU preproc/NMS bottleneck breakdown
  (+2) ONNX export + ONNX Runtime GPU benchmark + numerical output deviation vs PyTorch FP32

Run from repo root:
    python submission/yolox/bench_yolox.py
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
YOLOX_DIR = ROOT / "data" / "yolox" / "YOLOX"
CKPT_PATH = ROOT / "data" / "yolox" / "yolox_tiny.pth"
IMG_PATH = YOLOX_DIR / "assets" / "dog.jpg"
ONNX_PATH = ROOT / "data" / "yolox" / "yolox_tiny.onnx"
OUT_PATH = ROOT / "results" / "yolox" / "bench_yolox.json"

# Expose PyTorch's bundled CUDA/cuDNN DLLs to onnxruntime-gpu on Windows
_torch_lib = Path(torch.__file__).parent / "lib"
if _torch_lib.exists():
    os.environ["PATH"] = str(_torch_lib) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(_torch_lib))

if str(YOLOX_DIR) not in sys.path:
    sys.path.insert(0, str(YOLOX_DIR))

import importlib.util
import onnxruntime as ort  # noqa: E402
from yolox.exp import get_exp  # noqa: E402
from yolox.utils import postprocess  # noqa: E402


def _load_coco_classes() -> tuple[str, ...]:
    # Load coco_classes.py directly to avoid yolox.data.__init__ eagerly importing pycocotools.
    spec = importlib.util.spec_from_file_location(
        "yolox_coco_classes", YOLOX_DIR / "yolox" / "data" / "datasets" / "coco_classes.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.COCO_CLASSES


COCO_CLASSES = _load_coco_classes()

INPUT_SIZE = (416, 416)
WARMUP = 10
ITERS = 50


def preproc_yolox(img_bgr: np.ndarray, input_size: tuple[int, int] = INPUT_SIZE) -> tuple[np.ndarray, float]:
    """Standard YOLOX letterbox preprocessing (runs on CPU with OpenCV)."""
    padded = np.ones((input_size[0], input_size[1], 3), dtype=np.uint8) * 114
    r = min(input_size[0] / img_bgr.shape[0], input_size[1] / img_bgr.shape[1])
    resized = cv2.resize(
        img_bgr,
        (int(img_bgr.shape[1] * r), int(img_bgr.shape[0] * r)),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.uint8)
    padded[: resized.shape[0], : resized.shape[1]] = resized
    chw = np.ascontiguousarray(padded.transpose((2, 0, 1)), dtype=np.float32)
    return chw, r


def load_yolox_tiny() -> torch.nn.Module:
    exp = get_exp(str(YOLOX_DIR / "exps" / "default" / "yolox_tiny.py"), None)
    model = exp.get_model()
    # PyTorch 2.6+ defaults to weights_only=True; YOLOX 0.1.1rc0 ckpt needs weights_only=False
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    model.head.decode_in_inference = True
    return model


def summarize_detections(det_tensor: torch.Tensor | None, ratio: float) -> list[dict]:
    if det_tensor is None:
        return []
    det = det_tensor.detach().cpu().numpy()
    out = []
    for row in det:
        x1, y1, x2, y2, obj_conf, cls_conf, cls_id = row
        score = float(obj_conf * cls_conf)
        cid = int(cls_id)
        out.append({
            "class": COCO_CLASSES[cid],
            "score": round(score, 4),
            "bbox_xyxy": [round(float(v / ratio), 1) for v in (x1, y1, x2, y2)],
        })
    return out


def bench_pytorch_config(
    name: str,
    base_model: torch.nn.Module,
    img_bgr: np.ndarray,
    chw_single: np.ndarray,
    batch: int,
    fp16: bool,
    channels_last: bool,
    device: torch.device,
) -> dict:
    import copy

    model = copy.deepcopy(base_model).to(device).eval()
    if fp16:
        model = model.half()
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    x_np = np.repeat(chw_single[None, ...], batch, axis=0)
    x = torch.from_numpy(x_np).to(device)
    if fp16:
        x = x.half()
    if channels_last:
        x = x.to(memory_format=torch.channels_last)

    # 1. Pure GPU forward benchmark (warmup + sync + median)
    with torch.no_grad():
        for _ in range(WARMUP):
            _ = model(x)
        torch.cuda.synchronize()

        fwd_ms = []
        for _ in range(ITERS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(x)
            torch.cuda.synchronize()
            fwd_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. End-to-end breakdown: CPU preproc + H2D + GPU forward + NMS postprocess
    pre_ms, h2d_ms, nms_ms, e2e_ms = [], [], [], []
    with torch.no_grad():
        for _ in range(15):
            t0 = time.perf_counter()
            batch_np = np.stack([preproc_yolox(img_bgr)[0] for _ in range(batch)], axis=0)
            t1 = time.perf_counter()

            xb = torch.from_numpy(batch_np).to(device)
            if fp16:
                xb = xb.half()
            if channels_last:
                xb = xb.to(memory_format=torch.channels_last)
            torch.cuda.synchronize()
            t2 = time.perf_counter()

            preds = model(xb)
            torch.cuda.synchronize()
            t3 = time.perf_counter()

            _ = postprocess(preds.float(), num_classes=80, conf_thre=0.3, nms_thre=0.45)
            torch.cuda.synchronize()
            t4 = time.perf_counter()

            pre_ms.append((t1 - t0) * 1000.0)
            h2d_ms.append((t2 - t1) * 1000.0)
            nms_ms.append((t4 - t3) * 1000.0)
            e2e_ms.append((t4 - t0) * 1000.0)

    med_fwd = statistics.median(fwd_ms)
    p95_fwd = sorted(fwd_ms)[int(0.95 * (len(fwd_ms) - 1))]
    med_pre = statistics.median(pre_ms)
    med_h2d = statistics.median(h2d_ms)
    med_nms = statistics.median(nms_ms)
    med_e2e = statistics.median(e2e_ms)

    return {
        "name": name,
        "batch": batch,
        "fp16": fp16,
        "channels_last": channels_last,
        "gpu_fwd_median_ms": round(med_fwd, 3),
        "gpu_fwd_p95_ms": round(p95_fwd, 3),
        "gpu_fwd_img_s": round(batch / (med_fwd / 1000.0), 1),
        "e2e_median_ms": round(med_e2e, 3),
        "e2e_img_s": round(batch / (med_e2e / 1000.0), 1),
        "breakdown_ms": {
            "cpu_preproc": round(med_pre, 3),
            "h2d": round(med_h2d, 3),
            "gpu_forward": round(med_fwd, 3),
            "postprocess_nms": round(med_nms, 3),
        },
        "cpu_preproc_pct": round(100.0 * med_pre / max(med_e2e, 1e-6), 1),
    }


def export_and_bench_onnx(
    base_model: torch.nn.Module,
    chw_single: np.ndarray,
    pt_ref_out: np.ndarray,
    ratio: float,
) -> dict:
    # Export on CPU FP32 with legacy TorchScript exporter (dynamo=False) for YOLOX 0.3.0 compatibility
    dummy = torch.from_numpy(chw_single[None, ...]).float()
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        base_model,
        dummy,
        str(ONNX_PATH),
        input_names=["images"],
        output_names=["output"],
        dynamic_axes={"images": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    avail = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(ONNX_PATH), providers=providers)
    active_providers = sess.get_providers()

    # Accuracy deviation on dog.jpg (batch=1)
    ort_out_b1 = sess.run(["output"], {"images": chw_single[None, ...]})[0]
    diff = np.abs(ort_out_b1 - pt_ref_out)
    max_abs_diff = float(diff.max())
    mean_abs_diff = float(diff.mean())

    ort_det = postprocess(torch.from_numpy(ort_out_b1.copy()), num_classes=80, conf_thre=0.3, nms_thre=0.45)[0]
    ort_boxes = summarize_detections(ort_det, ratio)

    # Compare detected boxes directly vs PyTorch FP32 reference
    pt_det_ref = postprocess(torch.from_numpy(pt_ref_out.copy()), num_classes=80, conf_thre=0.3, nms_thre=0.45)[0]
    pt_boxes_ref = summarize_detections(pt_det_ref, ratio)
    box_coord_max_diff = None
    score_max_diff = None
    if len(ort_boxes) == len(pt_boxes_ref) and all(a["class"] == b["class"] for a, b in zip(ort_boxes, pt_boxes_ref)):
        box_coord_max_diff = max(
            abs(c1 - c2) for a, b in zip(ort_boxes, pt_boxes_ref) for c1, c2 in zip(a["bbox_xyxy"], b["bbox_xyxy"])
        )
        score_max_diff = max(abs(a["score"] - b["score"]) for a, b in zip(ort_boxes, pt_boxes_ref))

    # Benchmark ORT at batch=1 and batch=16
    ort_runs = []
    for batch in (1, 16):
        x_np = np.repeat(chw_single[None, ...], batch, axis=0)
        for _ in range(WARMUP):
            _ = sess.run(["output"], {"images": x_np})
        times_ms = []
        for _ in range(ITERS):
            t0 = time.perf_counter()
            _ = sess.run(["output"], {"images": x_np})
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(times_ms)
        p95 = sorted(times_ms)[int(0.95 * (len(times_ms) - 1))]
        ort_runs.append({
            "name": f"ort_{'cuda' if 'CUDAExecutionProvider' in active_providers else 'cpu'}_fp32_b{batch}",
            "batch": batch,
            "provider": active_providers[0],
            "median_ms": round(med, 3),
            "p95_ms": round(p95, 3),
            "img_s": round(batch / (med / 1000.0), 1),
        })

    return {
        "onnx_file": str(ONNX_PATH.relative_to(ROOT)),
        "onnx_size_mb": round(ONNX_PATH.stat().st_size / 1e6, 2),
        "ort_version": ort.__version__,
        "available_providers": avail,
        "active_providers": active_providers,
        "max_abs_diff_vs_pt_fp32": max_abs_diff,
        "mean_abs_diff_vs_pt_fp32": mean_abs_diff,
        "detected_box_max_px_diff": box_coord_max_diff,
        "detected_score_max_diff": score_max_diff,
        "detections_dog": ort_boxes,
        "runs": ort_runs,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for YOLOX benchmark"
    device = torch.device("cuda")
    img_bgr = cv2.imread(str(IMG_PATH))
    assert img_bgr is not None, f"Could not read {IMG_PATH}"
    chw_single, ratio = preproc_yolox(img_bgr, INPUT_SIZE)

    print(f"Bonus 2 · YOLOX-tiny on {torch.cuda.get_device_name(0)}")
    print(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | ORT {ort.__version__}\n")

    # Part 2a: Load & verify inference on dog.jpg
    base_model = load_yolox_tiny()
    with torch.no_grad():
        x1_gpu = torch.from_numpy(chw_single[None, ...]).to(device)
        m_gpu = load_yolox_tiny().to(device)
        pt_ref_out = m_gpu(x1_gpu).cpu().numpy()
        pt_det = postprocess(torch.from_numpy(pt_ref_out.copy()), num_classes=80, conf_thre=0.3, nms_thre=0.45)[0]
    pt_boxes = summarize_detections(pt_det, ratio)

    print("=== Part 2a: Detections on dog.jpg (PyTorch FP32, conf>=0.3) ===")
    for b in pt_boxes:
        print(f"  {b['class']:10s} score={b['score']:.3f}  bbox={b['bbox_xyxy']}")

    # Part 2b: Optimization matrix (batch, fp16, channels_last) + bottleneck breakdown
    configs = [
        ("pt_fp32_b1", 1, False, False),
        ("pt_fp32_b8", 8, False, False),
        ("pt_fp32_b16", 16, False, False),
        ("pt_fp16_b16", 16, True, False),
        ("pt_fp16_cl_b16", 16, True, True),
    ]
    pt_runs = [bench_pytorch_config(n, base_model, img_bgr, chw_single, b, f16, cl, device) for n, b, f16, cl in configs]

    print("\n=== Part 2b: PyTorch Optimization & Bottleneck Breakdown ===")
    hdr = f"{'Config':16s} {'B':>3} {'GPU(ms)':>8} {'GPU img/s':>10} {'Pre(ms)':>8} {'NMS(ms)':>8} {'E2E(ms)':>8} {'E2E img/s':>10} {'CPU Pre%':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in pt_runs:
        bd = r["breakdown_ms"]
        print(
            f"{r['name']:16s} {r['batch']:3d} {r['gpu_fwd_median_ms']:8.2f} {r['gpu_fwd_img_s']:10.1f} "
            f"{bd['cpu_preproc']:8.2f} {bd['postprocess_nms']:8.2f} {r['e2e_median_ms']:8.2f} "
            f"{r['e2e_img_s']:10.1f} {r['cpu_preproc_pct']:7.1f}%"
        )

    # Part 2c: ONNX export + ONNX Runtime GPU + output deviation
    print("\n=== Part 2c: ONNX Export & ONNX Runtime GPU ===")
    onnx_res = export_and_bench_onnx(base_model, chw_single, pt_ref_out, ratio)
    print(f"ONNX file: {onnx_res['onnx_file']} ({onnx_res['onnx_size_mb']} MB)")
    print(f"ORT providers: {onnx_res['active_providers']}")
    print(f"Output diff vs PyTorch FP32: max_abs={onnx_res['max_abs_diff_vs_pt_fp32']:.3e}, mean_abs={onnx_res['mean_abs_diff_vs_pt_fp32']:.3e}")
    print(f"Detected boxes diff: max_px_diff={onnx_res['detected_box_max_px_diff']}, max_score_diff={onnx_res['detected_score_max_diff']}")
    print(f"Detections matched: PyTorch={len(pt_boxes)} boxes, ORT={len(onnx_res['detections_dog'])} boxes")
    for r in onnx_res["runs"]:
        print(f"  {r['name']:24s} batch={r['batch']:2d}  median={r['median_ms']:6.2f} ms  p95={r['p95_ms']:6.2f} ms  img/s={r['img_s']:8.1f}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "python": sys.version.split()[0],
        "yolox_tag": "0.3.0",
        "weights_release": "0.1.1rc0/yolox_tiny.pth",
        "input_size": list(INPUT_SIZE),
        "detections_dog_pt": pt_boxes,
        "pytorch_runs": pt_runs,
        "onnx": onnx_res,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
