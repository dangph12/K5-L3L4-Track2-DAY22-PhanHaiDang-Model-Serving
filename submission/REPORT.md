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

**Ngưỡng gate** (đã ghi trong `submission/gate.json` lúc `2026-12-08T20:53:19`, trước thời điểm đo `2026-12-08T21:22:55`):
- `max_mean_kld ≤ 0.05` · `min_same_top_pct ≥ 88 %` · `max_vi_drop_pts ≤ 5` điểm %.
- Lý do: Trợ lý Vận hành cần gọi đúng tool và trả lời chính xác dữ liệu đơn hàng tiếng Việt nên cần giữ phân phối sát BF16 (`mean KLD ≤ 0.05`, trùng top-1 ≥ 88 %) và không tụt quá 5 điểm % (~1–2/30 câu) trên 30 task LogiX tiếng Việt.

Base logits 16-bit (`Qwen3-1.7B-BF16.kld`, 620 MB, 8 chunk × 512 token trên `data/logix/kld_text.txt`) được tự tính từ `Qwen3-1.7B-BF16.gguf`. Khi chạy `llama-bench` trên chính `Qwen3-1.7B-BF16.gguf` (3,21 GiB), GTX 1050 4 GB VRAM gặp `ErrorOutOfDeviceMemory` lúc cấp compute buffer 313 MiB nên bảng ladder đo hai bản có thể deploy trên GPU này là `Q4_K_M` và `Q8_0` (`llama-bench -p 512 -n 128 -r 5`, KLD 8 chunk so với BF16, 30 task tiếng Việt greedy so với `Q8_0`):

| Bản | GiB | `tg128` (t/s) | `pp512` (t/s) | mean KLD | top-1 % | PPL ratio | VN /30 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-1.7B-Q4_K_M` | 1.03 | **45.4 ± 1.7** | 310.9 ± 0.3 | 0.0187 | 90.54 | 1.0146 | 21/30 (70.0 %) | **QUA** |
| `Qwen3-1.7B-Q8_0` | 1.71 | **32.0 ± 1.0** | 313.1 ± 0.9 | 0.0013 | 96.91 | 1.0016 | 22/30 (73.3 %) | **QUA** |

**Nhận xét:**
- **Quant tăng tốc pha decode, không tăng tốc pha prefill:** từ `Q8_0` xuống `Q4_K_M`, tốc độ decode `tg128` tăng **+41,9 %** (`32.0 → 45.4 t/s`) vì mỗi bước decode phải đọc lại toàn bộ trọng số (memory-bandwidth bound) và `Q4_K_M` nhỏ hơn ~40 % dung lượng (`1.71 → 1.03 GiB`). Ngược lại, prefill `pp512` gần như đứng yên (`313.1` vs `310.9 t/s`, chênh < 1 %) vì prefill bị giới hạn bởi năng lực tính toán (compute-bound).
- **Cả hai bản đều QUA gate:** `Q4_K_M` đạt `mean KLD = 0.0187` (≤ 0,05), `same-top = 90.54 %` (≥ 88 %), và chỉ kém `Q8_0` đúng 1/30 câu tiếng Việt (tụt 3,33 điểm % ≤ 5 điểm %), đồng thời tiết kiệm ~0,68 GiB VRAM quý giá trên GTX 1050 4 GB để dành cho KV cache nhiều slot. Do đó chọn **`Qwen3-1.7B-Q4_K_M.gguf`** đưa vào Task 4.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO và dự đoán trước khi đo:** SLO cố định **TTFT p95 ≤ 2 s**, **ITL ≤ 100 ms**, tải open-loop Poisson (`shared` prefix đã warm-up mọi slot, `--n 20`, `--n-predict 32`, `ignore_eos=True`, `-c = 4096 × -np`). Dự đoán trên GTX 1050 Mobile 4 GB VRAM: `-np 2` sẽ dời knee cao hơn `-np 1` nhờ chồng lấp decode/prefill nhẹ, còn `-np 4` tiêu tốn gần 1,75 GiB KV cache (cộng 1,03 GiB weights ≈ 2,8 GiB VRAM) và làm chia nhỏ băng thông decode nên ITL tăng lên rõ rệt và knee khó vượt xa `-np 2`.

[điền sau khi đo: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
