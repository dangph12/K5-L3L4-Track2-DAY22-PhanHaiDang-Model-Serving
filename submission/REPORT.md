# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Phan Hải Đăng · Máy: i7-7700HQ, RAM 24 GB, GTX 1050 Mobile 4 GB VRAM (Windows 10, Vulkan backend) · Engine + phiên bản: llama.cpp b12970 (`llama serve` / `llama bench` / `llama perplexity`, commit `2d4f84836`)
Model: Qwen3-1.7B Q4_K_M + Q8_0 (tier `8gb`, 2,9 GB; dùng thay Qwen3-8B của đề do VRAM 4 GB; tải thêm Qwen3-1.7B-BF16 để tự tính base logits KLD) · Ngày đo: 08/12/2026

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | `results/sweep.json` |

## 1 · KV calculator

Công thức cho kiến trúc attention chuẩn (GQA, không sliding window, không hybrid/MLA):

$$\text{bytes/token} = 2 \times \text{layers} \times \text{kv\_heads} \times \text{head\_dim} \times \text{bytes/element}$$

Tính bằng `servekit/kv.py` (tất cả 5 config trong `data/configs/`, kiểu `f16` = 2 byte/element):
- **Qwen3-0.6B** và **Qwen3-1.7B** (28 layers, 8 kv_heads, head_dim 128): **114.688** B/token (112 KiB/token) → **448,00 MiB** ở `-c 4096` (3.584 MiB ở 32k).
- **Qwen3-4B** và **Qwen3-8B** (36 layers, 8 kv_heads, head_dim 128): **147.456** B/token (144 KiB/token) → **576,00 MiB** ở `-c 4096` (4.608 MiB ở 32k).
- **Qwen3-14B** (40 layers, 8 kv_heads, head_dim 128): **163.840** B/token (160 KiB/token) → **640,00 MiB** ở `-c 4096` (5.120 MiB ở 32k).

Đối chiếu trực tiếp với `llama serve` (`-m models/Qwen3-1.7B-Q4_K_M.gguf -c 4096 -np 1 -v`, offload 29/29 layer lên `Vulkan0` GTX 1050):
- **`f16`**: công thức **448,00 MiB** vs server báo **448,00 MiB** (lệch **0,00 %**).
- **`q8_0`** (`-ctk q8_0 -ctv q8_0 -fa on`, 34/32 byte/element): công thức **238,00 MiB** vs server báo **238,00 MiB** (lệch **0,00 %**).
- **`q4_0`** (`-ctk q4_0 -ctv q4_0 -fa on`, 18/32 byte/element): công thức **126,00 MiB** vs server báo **126,00 MiB** (lệch **0,00 %**).

Cả 3 mức đều lệch đúng **0,00 %** (≤ 2 %) vì Qwen3 dùng GQA full-attention thuần trên mọi layer, không có sliding window hay trạng thái tuyến tính cố định (hybrid/MLA — các trường hợp này được `kv_bytes_per_token` từ chối thay vì trả số sai). Lưu ý log với `-v` in 2 lượt `llama_kv_cache`: lượt đầu `0.00 MiB` là bước thử fit bộ nhớ, lượt sau là cấp phát thật.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** Với prompt ~3.032 token (khối system + 18 tool cố định ~2.990 token), bố cục A giữ nguyên prefix sẽ dùng lại gần hết KV cache (`cache_n ≈ 2990`, chỉ prefill vài chục token câu hỏi), còn bố cục B đặt đồng hồ lên đầu làm lệch token ngay đầu chuỗi nên mất prefix cache hoàn toàn (`cache_n` rất nhỏ) và TTFT chậm hơn A khoảng 15–30 lần. Với `--cache-reuse 256` trên B, dự đoán cơ chế dịch chuyển KV của llama.cpp không cứu được do token thay đổi nằm ở đầu prompt mới (không phải cắt bớt lịch sử), nên `B·reuse 256` sẽ gần bằng `B·reuse 0`.

**Kết quả đo thật** (`Qwen3-1.7B-Q4_K_M.gguf`, `-c 8192 -np 1`, 20 lượt mỗi biến thể sau 1 lượt warm-up):

| Biến thể | TTFT trung vị | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|
| `A·reuse 0` | **209** ms (0,21 s) | 42 | 2990 |
| `B·reuse 0` | **11566** ms (11,57 s) | 3018 | 14 |
| `B·reuse 256` | **11533** ms (11,53 s) | 3018 | 14 |

**Đối chiếu dự đoán và phân tích:**
- Chiều hướng đúng với dự đoán, nhưng **mức chênh lớn hơn dự đoán**: B chậm hơn A tới **~55 lần** (11566 ms vs 209 ms, thay vì 15–30 lần như đoán). Lý do thể hiện trực tiếp qua `timings`: A lấy lại được `cache_n = 2990` token và chỉ phải prefill `prompt_n = 42` token câu hỏi; ngược lại B chỉ khớp đúng `cache_n = 14` token mở đầu trước chuỗi thời gian và phải prefill lại gần như toàn bộ `3018` token mỗi lượt.
- `--cache-reuse 256` **không cứu được B** (TTFT 11533 ms, `cache_n = 14` giữ nguyên): vòng quét reuse trong `llama.cpp` chỉ bỏ qua token thừa nằm trong *cache cũ*, không bỏ qua token mới đã đổi của prompt hiện tại, nên một token đồng hồ thay đổi ở đầu chặn mọi khớp phía sau.
- **Thí nghiệm tuỳ chọn `--trim-demo`** (bỏ hẳn đoạn ghi chú ca trước ở đầu prompt thay vì đổi token): với `reuse 0`, lượt `new` vẫn mất **11474 ms** (`prompt_n = 3000`, `cache_n = 3`); còn với `--cache-reuse 256`, lượt `new` tái sử dụng được `cache_n = 3002` token (`prompt_n = 1`), kéo TTFT xuống còn **321 ms** (nhanh hơn ~36 lần). Kết luận: giữ phần system + tool cố định ở đầu prompt (layout A) là bắt buộc cho Trợ lý Vận hành; `--cache-reuse` chỉ có tác dụng khi cắt bỏ đoạn đầu (trim history).

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): [điền ba ngưỡng và một câu lý do]

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
