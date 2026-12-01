# InternalDocs-RAG · Thiết kế Scale 100× (Chatbot RAG tài liệu nội bộ)

File thông số kiểm tự động: [design.yaml](design.yaml) (`python run.py s3 check` đạt **23/23 checks**).
Bằng chứng đầu vào lấy trực tiếp từ [results/s1.json](../../results/s1.json) và [results/s2.json](../../results/s2.json).

---

## 1. Ứng dụng và tải

- **Ứng dụng:** `InternalDocs-RAG` — Chatbot hỏi-đáp tài liệu nội bộ (quy trình SOP, chính sách HR, tài liệu kỹ thuật/runbook) cho doanh nghiệp **5,000 nhân viên** kèm tích hợp bot trên Slack/Jira.
- **Đường đi của một request:** Người dùng gửi câu hỏi → `rag-gateway` (xác thực, kiểm tra Redis semantic cache; nếu cache miss thì gọi hybrid search BM25 + Qdrant) → `embed-rerank` (tạo vector câu hỏi + chấm điểm rerank top-20 đoạn văn bản chọn top-5) → `llm-serving` (vLLM sinh câu trả lời có trích dẫn nguồn, khoảng 200 output tokens) → trả streaming về client.
- **Giả định tải và lý do:**
  - Bản thử nghiệm chạy local phục vụ 50 người với đỉnh `0.25 req/s`. Scale **100×** lên 5,000 nhân viên + bot nội bộ cho **`peak_rps = 25 req/s`** (tương đương ~5% nhân viên gửi truy vấn trong cùng cửa sổ 10 giây vào đầu giờ sáng hoặc ngay sau các buổi họp chung).
  - Hệ số chênh đỉnh/trung bình **`peak_to_avg = 5.0`** → tải trung bình cả ngày là `5.0 req/s` (`432,000 req/ngày`).
  - **SLO:** **`p95 ≤ 2,500 ms`** end-to-end cho toàn bộ câu trả lời ~200 token (phản hồi đủ nhanh để nhân viên dùng liên tục trong lúc làm việc).
  - *Kịch bản nếu giả định sai:* Nếu tỷ lệ cache hit giảm từ `20%` về `0%` (tải thực tế vào GPU tăng 25% từ `20 → 25 req/s`) hoặc giờ cao điểm gấp đôi (`50 req/s`), hệ thống sẽ tự kích hoạt rate-limit theo user tại gateway, rút gọn ngữ cảnh xuống top-3 chunk và scale thêm replica burst.

---

## 2. Nút thắt nằm ở đâu, và dẫn chứng từ S1 & S2

| Tầng | Bản chất nút thắt | Giải thích & dẫn chứng từ đo đạc S1 / S2 |
|---|---|---|
| `rag-gateway` | **IO-bound** | Chờ phản hồi mạng từ Redis, Vector DB, `embed-rerank` và streaming từ `llm-serving`. Kết quả **S2** ([results/s2.json](../../results/s2.json)) cho thấy workload IO-bound (`w3`) đạt **7.73× với `async`** và **8.12× với `threads`** trên 8 worker; đồng thời mô phỏng autoscaler chứng minh worker IO-bound chỉ dùng tối đa **15% CPU** dù hàng đợi nghẽn tới 1,109 task (`policy_cpu` để `p95 wait = 133.0s`, còn `policy_queue` giữ đúng **`2.0s`**). |
| `embed-rerank` | **GPU-bound** (compute + batching) | Mỗi câu hỏi cần 1 lượt embed + 20 lượt cross-encoder rerank. Kết quả **S1** ([results/s1.json](../../results/s1.json)) chứng minh trên GPU thật (RTX 3060), kết hợp tăng batch + bỏ tiền xử lý CPU + FP16 đẩy throughput tăng **9.03×** (lên **`20,391 img/s`**, `p95 = 9.39 ms`, `T_cold = 0.23s`). Vì vậy tầng này cần dynamic batching + FP16 trên GPU. |
| `llm-serving` | **GPU memory-bandwidth & KV-cache bound** | Sinh token tự hồi quy (decode) bị giới hạn bởi băng thông VRAM đọc trọng số (16 GB ở FP16) và dung lượng VRAM dành cho KV cache khi nhiều request chạy đồng thời. Ngoài ra `T_cold = 35s` (load 16 GB weights) làm bài toán cold start gay gắt hơn nhiều so với model nhỏ S1 (`0.23s`). |

---

## 3. Sizing (3 tầng, Little's Law, Cold-start headroom & VRAM LLM)

Công thức chung: $\text{replicas}_{\text{peak}} = \lceil \lambda \cdot \text{share} / (X \cdot \rho) \rceil$, Little's Law $L = (\lambda \cdot \text{share}) \cdot W$, và headroom khởi động nguội $H_{\text{cold}} = (\lambda \cdot \text{share}) \cdot T_{\text{cold}}$. Với Redis semantic cache đạt hit rate `20%`, tầng GPU nhận `load_share = 0.8` (`20 req/s`).

| Tầng | $\lambda \cdot \text{share}$ (req/s) | $X$ / replica | $\rho$ | Replicas peak (min) | Latency $W$ (s) | In-flight $L = \lambda W$ | $T_{\text{cold}}$ (s) | Headroom $\lambda \cdot T_{\text{cold}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rag-gateway` | 25.0 | 12.0 | 0.70 | **3** (min 2) | 0.15 | **3.75** | 5.0 | 125 req |
| `embed-rerank` | 20.0 | 18.0 | 0.70 | **2** (min 1) | 0.08 | **1.60** | 12.0 | 240 req |
| `llm-serving` | 20.0 | 6.0 | 0.70 | **5** (min 2) | 1.80 | **36.00** | 35.0 | **700 req** |

- **Kiểm tra ngân sách độ trễ:** Tổng latency kỳ vọng `0.15 + 0.08 + 1.80 = 2.03s < 2.50s` SLO (`470 ms` đệm cho mạng và hàng đợi nhẹ).
- **Tính toán VRAM cho LLM (`Llama-3.1-8B-Instruct` FP16 trên 1× NVIDIA L40S 48 GB):**
  - Kiến trúc model: 8B tham số, 32 layers, GQA gồm 8 KV heads, `head_dim = 128`, độ chính xác FP16 (`2 bytes`).
  - **Weights VRAM:** $8 \times 10^9 \times 2\text{ B} \approx \mathbf{16.0\text{ GB}}$.
  - **KV cache mỗi token:** $2\text{ (K,V)} \times 32\text{ layers} \times 8\text{ kv\_heads} \times 128\text{ dim} \times 2\text{ B} = 131{,}072\text{ B} = \mathbf{128\text{ KB/token}}$.
  - Với ngữ cảnh RAG trung bình **2,048 tokens/request** (system prompt + top-5 chunks ~1,848 tok + 200 output tok): mỗi request tốn $2048 \times 128\text{ KB} = \mathbf{256\text{ MB}}$ KV cache.
  - Trên **L40S 48 GB**, sau khi trừ `16 GB` weights và `~4 GB` activation/CUDA graph overhead, còn **`28 GB` cho PagedAttention KV cache** → chứa tối đa $28 / 0.256 \approx \mathbf{109\text{ requests}}$ đồng thời/GPU.
  - Ở tải đỉnh (`L = 36` trên 5 replica), trung bình chỉ có **`7.2 req/GPU`** (~**`1.84 GB` KV cache**), nên vẫn cực kỳ an toàn kể cả khi tải đột biến gấp 3× hoặc có nhiều câu hỏi dài 4,096 token.

---

## 4. Kiến trúc và tín hiệu scale

```mermaid
flowchart LR
  U[5,000 Employees + Slack/Jira Bots] --> GW["rag-gateway (Deployment · CPU/asyncio)<br/>2..3 pods · scale: concurrency"]
  GW --> RC[(Redis Semantic Cache<br/>~20% hit)]
  GW --> VDB[(Qdrant + BM25<br/>Hybrid Search)]
  GW -->|80% miss| EMB["embed-rerank (InferenceService · L4)<br/>1..2 pods · scale: queue_depth"]
  EMB --> LLM["llm-serving (vLLM · L40S 48GB)<br/>2..5 pods · scale: vllm:num_requests_waiting"]
  PROM[Prometheus + KEDA] -. "queue_depth + cooldown 120s" .-> LLM
  KUEUE[Kueue ClusterQueue] -. "GPU quota & borrowing" .-> LLM
```

- **Loại workload & tín hiệu scale:**
  - `rag-gateway`: Kubernetes `Deployment` chạy FastAPI `asyncio` (tận dụng kết quả S2 `w3/async = 7.73×`), scale theo **`concurrency`** (số request in-flight). **Không dùng CPU** vì bài học S2 cho thấy pod IO-bound nghẽn hàng đợi nhưng CPU vẫn nằm dưới 15%.
  - `embed-rerank`: `InferenceService` (Text Embeddings Inference, FP16 dynamic batching), scale theo **`queue_depth`**.
  - `llm-serving`: `InferenceService` chạy vLLM continuous batching, scale theo **`vllm:num_requests_waiting`** qua KEDA (`pollingInterval: 5s`, `cooldownPeriod: 120s` để tránh scale-down quá vội rồi lại phải trả 35s cold start — đúng bài học `policy_queue` ở S2).

---

## 5. Lựa chọn GPU, chia sẻ và quota (Kueue)

- **Loại và số lượng GPU:**
  - Tầng `llm-serving`: **2–5× NVIDIA L40S (48 GB VRAM)**, chế độ **`dedicated` (1 GPU/replica)**. Chọn L40S thay vì A100-80GB vì model 8B FP16 + KV cache chỉ cần ~20–26 GB, L40S rẻ hơn đáng kể mà vẫn có 48 GB VRAM dư sức chạy continuous batching lớn.
  - Tầng `embed-rerank`: **1–2× NVIDIA L4 (24 GB VRAM)**, chế độ **`dedicated` (1 GPU/replica)**.
- **Vì sao chọn `dedicated` thay vì Time-slicing / MPS / MIG:**
  - `llm-serving` rất nhạy với độ trễ p95 và cần băng thông VRAM cao liên tục cho decode; dùng time-slicing gây context-switch latency spike, còn L40S/L4 không hỗ trợ MIG phần cứng như A100/H100. Tách riêng GPU cho tầng LLM (L40S) và tầng embed (L4) giúp cô lập hiệu năng và tối ưu chi phí theo từng loại tải.
- **Chia sẻ cụm giữa các team (Kueue):** Dùng `ClusterQueue` trong [03-autoscaling-and-quota.yaml](manifests/03-autoscaling-and-quota.yaml) cấp `nominalQuota: 5 L40S` và `2 L4` cho team RAG production, cho phép `borrowingLimit` (+2 L40S, +1 L4) mượn tạm GPU nhàn rỗi từ cụm batch/fine-tuning nội bộ vào giờ cao điểm mà không phá vỡ quota đảm bảo của team khác.

---

## 6. Manifest Kubernetes

Đặt trong [submission/s3/manifests/](manifests/) gồm 3 file YAML hợp lệ:
1. [01-llm-serving.yaml](manifests/01-llm-serving.yaml): `Deployment` + `Service` cho `llm-serving` (vLLM Llama-3.1-8B-Instruct FP16, `nvidia.com/gpu: 1` số nguyên, NVMe PVC chứa weights giảm cold start, `startupProbe` + `readinessProbe` gọi `/health` chỉ pass sau khi model load xong vào VRAM).
2. [02-rag-gateway-and-embed.yaml](manifests/02-rag-gateway-and-embed.yaml): `Deployment` cho `rag-gateway` (`readinessProbe` `/readyz`) và `Deployment` + `Service` cho `embed-rerank` (L4, `nvidia.com/gpu: 1`, `readinessProbe` `/health`).
3. [03-autoscaling-and-quota.yaml](manifests/03-autoscaling-and-quota.yaml): KEDA `ScaledObject` scale theo `vllm:num_requests_waiting` (min 2, max 5, cooldown 120s), `PodDisruptionBudget` (`minAvailable: 1`) và Kueue `ClusterQueue`.

---

## 7. Khi hệ thống hỏng (3 failure modes đặc thù của RAG)

| Tình huống hỏng hóc | Phát hiện (Detect) | Phản ứng (Respond) |
|---|---|---|
| **1. Bão preemption do cạn KV cache** khi nhiều người cùng hỏi trên tài liệu PDF rất dài (>8k token) | `vllm:gpu_cache_usage_perc > 0.85` hoặc `vllm:num_preemptions_total > 0` kéo dài 30s | Chặn trần `max_model_len = 4096` tại gateway, cắt bớt các chunk rerank điểm thấp, trả HTTP 429 cho truy vấn batch không khẩn cấp và scale-out ngay theo `queue_depth`. |
| **2. Sụt độ trễ do cold-start 35s lúc cao điểm đầu giờ sáng** khi pod L40S mới đang nạp 16 GB weights (`λ·T_cold = 700 req`) | `vllm:num_requests_waiting > 20` trong khi `starting_replicas > 0` và `p95 TTFT > 1.5s` | Duy trì sàn ấm `replicas_min = 2`, pre-warm theo lịch lúc 08:45 trước giờ cao điểm, gắn weights trên NVMe/PVC nội bộ (không tải lại từ S3), và trả phản hồi ngắn/cached khi hàng đợi vượt 2s. |
| **3. Suy giảm Vector DB hoặc Redis semantic cache** khiến cache hit tụt về 0% (tải vào GPU tăng vọt +25% từ `0.8 → 1.0`) hoặc mất ngữ cảnh gây ảo giác trích dẫn | `rag_cache_hit_ratio < 0.05` hoặc `vector_db_p95_ms > 200 ms` hoặc `empty_retrieval_rate > 5%` | Bật circuit-breaker bỏ qua Redis lỗi để đi thẳng sang BM25 + Qdrant read-replica, bật rate-limit theo user để bảo vệ tầng LLM khỏi +25% tải đột ngột, và trả thông báo "không đủ tài liệu trích dẫn" thay vì để LLM bịa câu trả lời. |

---

## 8. Chi phí và phương án rẻ hơn

- **Đơn giá tham khảo cloud on-demand:** L40S = **\$1.80 / GPU-giờ**, L4 = **\$0.80 / GPU-giờ**.
- **GPU-giờ/ngày:**
  - Mức tối thiểu (2 L40S + 1 L4 = 3 GPU chạy 24h): **`72 GPU-giờ/ngày`**.
  - Mức đỉnh (5 L40S + 2 L4 = 7 GPU chạy 24h): **`168 GPU-giờ/ngày`**.
- **Ước tính chi phí thực tế/ngày** (6 giờ peak ở 7 GPU + 18 giờ bình thường ở 3 GPU):
  - L40S: $(6 \times 5 + 18 \times 2) = 66\text{ GPU-h} \times \$1.80 = \$118.80/\text{ngày}$.
  - L4: $(6 \times 2 + 18 \times 1) = 30\text{ GPU-h} \times \$0.80 = \$24.00/\text{ngày}$.
  - Tổng = **\$142.80/ngày** (~96 GPU-giờ/ngày) trên `432,000 req/ngày` → **`$0.33 / 1,000 requests`**.
- **Phương án rẻ hơn & cái giá phải trả:**
  - Lượng tử hóa `Llama-3.1-8B-Instruct` xuống **AWQ 4-bit** (weights giảm từ `16 GB → ~5.5 GB`) để chuyển tầng `llm-serving` từ L40S (\$1.80/h) sang **L4 24 GB (\$0.80/h)** (vẫn còn ~15 GB cho KV cache) kết hợp **Spot GPU** cho 3 replica burst → giảm khoảng **50% chi phí** (còn ~\$70/ngày, ~\$0.16 / 1,000 requests).
  - **Đánh đổi:** Mô hình 4-bit có thể giảm nhẹ độ chính xác khi tổng hợp trích dẫn dài/phức tạp (cần đánh giá bằng bộ test QA nội bộ trước khi bật production), và GPU Spot có rủi ro bị thu hồi giữa giờ cao điểm khiến hệ thống phải chịu thêm 35s cold start (cần giữ 2 replica nền on-demand).
