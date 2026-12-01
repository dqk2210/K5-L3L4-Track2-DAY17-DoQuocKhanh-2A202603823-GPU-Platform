# Bonus 4 · Viết lại Bậc 5 (Shard) bằng Ray local vs `multiprocessing` (`spawn`) (+1đ)

- **Script chạy:** [submission/s2/bench_ray_shard.py](bench_ray_shard.py) (`python submission/s2/bench_ray_shard.py`)
- **Kết quả đo:** [results/s2/bonus_ray_shard.json](../../results/s2/bonus_ray_shard.json)
- **Môi trường:** Ray `2.60.1`, Python `3.12.10`, Windows 11, cùng tập 6,000 kiện (`seed = 7`), 4 worker, cùng hàm chia `lab/s2/shard.py` (`blake2b` trên `parcel_id`) và workload `w2_checksum`.

## 1. Bảng so sánh số đo thực tế

| Cấu hình | Thời gian wall (s) | Xử lý đúng 1 lần | Trùng / Mất | Imbalance | Ghi chú |
|---|---:|---:|---:|---:|---|
| `multiprocessing` (`spawn`, [distdata.py](../../lab/s2/distdata.py)) | **4.093 s** | 6000 / 6000 | 0 / 0 | 1.031× | Spawn 4 process mới + pickle `ids` 4 lần |
| `ray.init(num_cpus=4)` (khởi tạo cụm 1 lần) | 3.392 s | — | — | — | Chi phí dựng Ray local cluster lần đầu |
| Ray local — lượt cold đầu tiên | 1.122 s *(tổng gồm init: 4.514 s)* | 6000 / 6000 | 0 / 0 | 1.031× | Khởi tạo worker lần đầu trong cụm |
| **Ray local — lượt warm** | **1.061 s** (**nhanh hơn 3.86×**) | **6000 / 6000** | **0 / 0** | **1.031×** | Tái sử dụng worker pool + Plasma Object Store |

- Thời gian tính thuần trên mỗi worker ở cả hai cách đều tương đương nhau (`0.87–0.91s` với `mp spawn` và `0.92–1.00s` với Ray warm) với phân bố kiện giống hệt (`rank 0: 1525`, `rank 1: 1447`, `rank 2: 1481`, `rank 3: 1547`).
- Chênh lệch **3.86×** ở wall time (`4.093s` vs `1.061s`) đến hoàn toàn từ việc `mp spawn` mất hơn 3 giây để khởi động lại 4 tiến trình Python và truyền dữ liệu mỗi lần chạy, trong khi Ray giữ worker nóng sẵn và chia sẻ danh sách `ids` qua `ray.put(ids)` (Plasma shared memory object store).

## 2. So sánh độ phức tạp code và vận hành

- **`multiprocessing` (`spawn`):** Cần quản lý thủ công `mp.get_context("spawn")`, tạo `Queue`, vòng lặp `Process.start()`, đọc đúng `n` kết quả `out.get()`, gọi `join()`, giữ guard `if __name__ == "__main__":` và bảo đảm mọi hàm truyền sang worker đều top-level để pickle được. Muốn mở rộng từ 1 máy sang nhiều máy phải viết lại toàn bộ tầng mạng/RPC.
- **Ray local:** Chỉ cần gắn `@ray.remote` lên hàm worker, đẩy dữ liệu dùng chung 1 lần bằng `ids_ref = ray.put(ids)` rồi thu kết quả bằng một dòng `ray.get([_ray_shard_worker.remote(r, n, ids_ref) for r in range(n)])`. Không cần tự tạo `Queue` hay quản lý vòng đời process, và cùng đoạn code này có thể chạy trên cụm nhiều node khi đổi `ray.init(address=...)`.
- **Đánh đổi:** Với script chạy 1 lần rất ngắn (vài giây), chi phí `ray.init()` (~3.4s) khiến tổng thời gian lần đầu (`4.51s`) hơi lâu hơn `mp spawn` (`4.09s`). Ray phát huy lợi thế rõ nhất khi cụm sống lâu và xử lý nhiều batch/job liên tiếp (từ job thứ 2 trở đi nhanh hơn gần 4×).
