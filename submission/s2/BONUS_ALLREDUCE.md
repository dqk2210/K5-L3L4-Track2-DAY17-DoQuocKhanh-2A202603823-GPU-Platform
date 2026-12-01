# Bonus 3 · `torch.distributed` (gloo CPU) all-reduce vs công thức Ring (+2đ)

- **Script chạy:** [submission/s2/bench_allreduce.py](bench_allreduce.py) (`python submission/s2/bench_allreduce.py`)
- **Kết quả đo:** [results/s2/bonus_allreduce.json](../../results/s2/bonus_allreduce.json)
- **Môi trường:** PyTorch `2.14.1+cu126`, backend `gloo` trên CPU (Windows 11, 12 cores), warmup 3 lượt, đo median 15 lượt, có kiểm tra tổng đúng `N*(N+1)/2` ở mọi cấu hình.

## 1. Bảng kết quả đo và so sánh với công thức Ring

Công thức lý thuyết cho Ring All-Reduce (gồm pha reduce-scatter và all-gather):

$$T_{\text{ring}}(N, S) = \frac{2(N - 1)}{N} \cdot \frac{S}{B}$$

Trong đó $\text{BusBW} = \frac{2(N-1)}{N} \cdot \frac{S}{T_{\text{meas}}}$. Lấy băng thông tham chiếu $B_{\text{ref}} = 0.187\text{ GB/s}$ tại $(N=2, S=64\text{ MB})$:

| `N` | `S` (MB) | `2(N-1)/N` | `Meas` median (ms) | `p95` (ms) | `Ring` theo $B_{\text{ref}}$ (ms) | `Meas / Ring` | `BusBW` (GB/s) | Đúng? |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 1 | 1.000 | 1.31 | 14.59 | 5.61 | 0.23× | 0.800 | YES |
| 2 | 4 | 1.000 | 8.34 | 29.39 | 22.43 | 0.37× | 0.503 | YES |
| 2 | 16 | 1.000 | 89.06 | 119.52 | 89.72 | 0.99× | 0.188 | YES |
| 2 | 64 | 1.000 | 358.58 | 457.94 | 358.87 | 1.00× | 0.187 | YES |
| 3 | 1 | 1.333 | 1.15 | 1.48 | 7.48 | 0.15× | 1.220 | YES |
| 3 | 4 | 1.333 | 5.63 | 7.29 | 29.91 | 0.19× | 0.993 | YES |
| 3 | 16 | 1.333 | 21.63 | 37.42 | 119.62 | 0.18× | 1.034 | YES |
| 3 | 64 | 1.333 | 122.74 | 191.45 | 478.48 | 0.26× | 0.729 | YES |
| 4 | 1 | 1.500 | 1.60 | 1.78 | 8.41 | 0.19× | 0.981 | YES |
| 4 | 4 | 1.500 | 7.92 | 14.61 | 33.64 | 0.24× | 0.795 | YES |
| 4 | 16 | 1.500 | 40.08 | 68.07 | 134.58 | 0.30× | 0.628 | YES |
| 4 | 64 | 1.500 | 151.18 | 176.08 | 538.31 | 0.28× | 0.666 | YES |

## 2. Phân tích sai lệch giữa thực đo và công thức lý thuyết

1. **Khi so `N = 3` với `N = 4` ở tensor lớn (`64 MB`), số đo bám rất sát công thức Ring:**
   - Tỷ lệ lý thuyết giữa $N=4$ và $N=3$: $\frac{1.500}{1.333} = \mathbf{1.125\times}$.
   - Tỷ lệ thực đo: $\frac{151.18}{122.74} = \mathbf{1.23\times}$ (lệch chỉ ~9% so với lý thuyết).
   - Nếu chọn $B = 0.729\text{ GB/s}$ (tại $N=3, 64\text{ MB}$), công thức dự đoán $N=4, 64\text{ MB}$ là `138.1 ms`, rất gần thực tế `151.2 ms`. Phần chậm thêm ~9% đến từ việc cả 4 process chạy chung trên **một laptop duy nhất** (dùng chung băng thông RAM và stack TCP loopback `127.0.0.1`), không có 4 card mạng độc lập như cụm nhiều node.
2. **Hiện tượng suy giảm băng thông mạnh ở `N = 2` khi $S \ge 16\text{ MB}$:**
   - Ở `1 MB`, `N = 2` đạt `BusBW = 0.800 GB/s` (tương đương `N = 3, 4`). Tuy nhiên từ `16 MB` trở lên, `BusBW` của `N = 2` tụt xuống `0.187 GB/s` (`358.6 ms` cho 64 MB — chậm gần gấp 3 lần so với `N = 3` chỉ mất `122.7 ms`).
   - Nguyên nhân là với $N=2$ và buffer lớn trên Windows TCP loopback, cách Gloo trao đổi khối dữ liệu lớn trực tiếp giữa hai peer dễ chạm giới hạn cửa sổ gửi/nhận TCP và cơ chế delayed-ACK, trong khi ở `N = 3, 4` Gloo chia nhỏ chunk và pipeline theo vòng (`ring_chunked`) nên tận dụng băng thông loopback tốt hơn hẳn (`0.67–1.03 GB/s`).
3. **Với tensor nhỏ (`1 MB`):** Thời gian gần như bị chi phối bởi độ trễ cố định $\alpha$ của barrier và TCP loopback (`~1.15–1.60 ms`), nên mô hình tuyến tính thuần theo $S/B$ không phản ánh đầy đủ nếu thiếu số hạng độ trễ cố định $\alpha$.
