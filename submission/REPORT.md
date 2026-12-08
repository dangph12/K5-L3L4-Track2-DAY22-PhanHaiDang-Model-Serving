# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Phan Hải Đăng · Máy: i7-7700HQ, RAM 24 GB, GTX 1050 Mobile 4 GB VRAM (Windows 10, Vulkan backend) · Engine + phiên bản: llama.cpp b12970 (`llama serve` / `llama bench` / `llama perplexity`, commit `2d4f84836`)
Model: Qwen3-1.7B Q4_K_M + Q8_0 (tier `8gb`, 2,9 GB; dùng thay Qwen3-8B của đề do VRAM 4 GB; tải thêm Qwen3-1.7B-BF16 để tự tính base logits KLD) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama.cpp` b12970 (`llama serve`, Vulkan trên GTX 1050 Mobile) với **`Qwen3-1.7B-Q4_K_M.gguf`**, **`-np 1`** (`-c 4096`), giữ khối system + 18 tool cố định ở đầu prompt (layout A, giúp TTFT trung vị còn 209 ms thay vì 11566 ms). Bản `Q4_K_M` **QUA** cả hai cửa gate đã chốt trước khi đo (mean KLD 0.0187 <= 0.05, top-1 90.54 % >= 88 %, 21/30 câu tiếng Việt chỉ kém Q8_0 1 câu, tức tụt 3.33 điểm % <= 5 điểm %) trong khi nhanh hơn Q8_0 **+41,9 %** ở decode (`45.4` vs `32.0 t/s`) và tiết kiệm 0,68 GiB VRAM. Dưới SLO TTFT p95 <= 2 s và ITL <= 100 ms, `-np 1` đạt knee **0.50** req/s (p95 TTFT `1.90 s`, ITL p50 `27 ms`, goodput tại knee `0.462` req/s, goodput tối đa `0.537` req/s); `-np 2` đẩy ITL lên 32-46 ms và vỡ ngưỡng TTFT p95 sớm hơn (knee `0.25` req/s), còn `-np 4` bị tràn VRAM làm đổ 4/29 layer sang CPU khiến ITL vọt lên 81-160 ms (vỡ SLO ITL, goodput sập xuống `0.159` req/s).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-1.7B-Q4_K_M` (QUA gate) | `results/quant.json` |
| Số slot (-np) | `1` (`-c 4096`) | `results/sweep.json` |
| Knee dưới SLO (req/s) | `0.5` (`0.50` req/s; goodput tại knee `0.462`, max `0.537`) | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 <= 2 s · ITL <= 100 ms | `results/sweep.json` |

## 1 · KV calculator

Công thức cho kiến trúc attention chuẩn (GQA, không sliding window, không hybrid/MLA):

```text
bytes/token = 2 * layers * kv_heads * head_dim * bytes/element
```

Tính bằng `servekit/kv.py` (tất cả 5 config trong `data/configs/`, kiểu `f16` = 2 byte/element):
- **Qwen3-0.6B** và **Qwen3-1.7B** (28 layers, 8 kv_heads, head_dim 128): **114.688** B/token (112 KiB/token), tương đương **448,00 MiB** ở `-c 4096` (3.584 MiB ở 32k).
- **Qwen3-4B** và **Qwen3-8B** (36 layers, 8 kv_heads, head_dim 128): **147.456** B/token (144 KiB/token), tương đương **576,00 MiB** ở `-c 4096` (4.608 MiB ở 32k).
- **Qwen3-14B** (40 layers, 8 kv_heads, head_dim 128): **163.840** B/token (160 KiB/token), tương đương **640,00 MiB** ở `-c 4096` (5.120 MiB ở 32k).

Đối chiếu trực tiếp với `llama serve` (`-m models/Qwen3-1.7B-Q4_K_M.gguf -c 4096 -np 1 -v`, offload 29/29 layer lên `Vulkan0` GTX 1050):
- **`f16`**: công thức **448,00 MiB** vs server báo **448,00 MiB** (lệch **0,00 %**).
- **`q8_0`** (`-ctk q8_0 -ctv q8_0 -fa on`, 34/32 byte/element): công thức **238,00 MiB** vs server báo **238,00 MiB** (lệch **0,00 %**).
- **`q4_0`** (`-ctk q4_0 -ctv q4_0 -fa on`, 18/32 byte/element): công thức **126,00 MiB** vs server báo **126,00 MiB** (lệch **0,00 %**).

Cả 3 mức đều lệch đúng **0,00 %** (<= 2 %) vì Qwen3 dùng GQA full-attention thuần trên mọi layer, không có sliding window hay trạng thái tuyến tính cố định (với hybrid/MLA, hàm `kv_bytes_per_token` chủ động từ chối thay vì trả số sai). Lưu ý log với `-v` in 2 lượt `llama_kv_cache`: lượt đầu `0.00 MiB` là bước thử fit bộ nhớ, lượt sau là cấp phát thật.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** Với prompt khoảng 3.032 token (khối system + 18 tool cố định khoảng 2.990 token), bố cục A giữ nguyên prefix sẽ dùng lại gần hết KV cache (`cache_n` khoảng 2990, chỉ prefill vài chục token câu hỏi), còn bố cục B đặt đồng hồ lên đầu làm lệch token ngay đầu chuỗi nên mất prefix cache hoàn toàn (`cache_n` rất nhỏ) và TTFT chậm hơn A khoảng 15-30 lần. Với `--cache-reuse 256` trên B, dự đoán cơ chế dịch chuyển KV của llama.cpp không cứu được do token thay đổi nằm ở đầu prompt mới (không phải cắt bớt lịch sử), nên `B, reuse 256` sẽ gần bằng `B, reuse 0`.

**Kết quả đo thật** (`Qwen3-1.7B-Q4_K_M.gguf`, `-c 8192 -np 1`, 20 lượt mỗi biến thể sau 1 lượt warm-up):

| Biến thể | TTFT trung vị | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|
| `A, reuse 0` | **209** ms (0,21 s) | 42 | 2990 |
| `B, reuse 0` | **11566** ms (11,57 s) | 3018 | 14 |
| `B, reuse 256` | **11533** ms (11,53 s) | 3018 | 14 |

**Đối chiếu dự đoán và phân tích:**
- Chiều hướng đúng với dự đoán, nhưng **mức chênh lớn hơn dự đoán**: B chậm hơn A tới khoảng **55 lần** (11566 ms vs 209 ms, thay vì 15-30 lần như đoán). Lý do thể hiện trực tiếp qua `timings`: A lấy lại được `cache_n = 2990` token và chỉ phải prefill `prompt_n = 42` token câu hỏi; ngược lại B chỉ khớp đúng `cache_n = 14` token mở đầu trước chuỗi thời gian và phải prefill lại gần như toàn bộ `3018` token mỗi lượt.
- `--cache-reuse 256` **không cứu được B** (TTFT 11533 ms, `cache_n = 14` giữ nguyên): vòng quét reuse trong `llama.cpp` chỉ bỏ qua token thừa nằm trong *cache cũ*, không bỏ qua token mới đã đổi của prompt hiện tại, nên một token đồng hồ thay đổi ở đầu chặn mọi khớp phía sau.
- **Thí nghiệm tuỳ chọn `--trim-demo`** (bỏ hẳn đoạn ghi chú ca trước ở đầu prompt thay vì đổi token): với `reuse 0`, lượt `new` vẫn mất **11474 ms** (`prompt_n = 3000`, `cache_n = 3`); còn với `--cache-reuse 256`, lượt `new` tái sử dụng được `cache_n = 3002` token (`prompt_n = 1`), kéo TTFT xuống còn **321 ms** (nhanh hơn khoảng 36 lần). Kết luận: giữ phần system + tool cố định ở đầu prompt (layout A) là bắt buộc cho Trợ lý Vận hành; `--cache-reuse` chỉ có tác dụng khi cắt bỏ đoạn đầu (trim history).

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

**Ngưỡng gate** (đã ghi trong `submission/gate.json` lúc `2026-12-08T20:53:19`, trước thời điểm đo `2026-12-08T21:22:55`):
- `max_mean_kld <= 0.05`, `min_same_top_pct >= 88 %`, `max_vi_drop_pts <= 5` điểm %.
- Lý do: Trợ lý Vận hành cần gọi đúng tool và trả lời chính xác dữ liệu đơn hàng tiếng Việt nên cần giữ phân phối sát BF16 (`mean KLD <= 0.05`, trùng top-1 >= 88 %) và không tụt quá 5 điểm % (1-2/30 câu) trên 30 task LogiX tiếng Việt.

Base logits 16-bit (`Qwen3-1.7B-BF16.kld`, 620 MB, 8 chunk x 512 token trên `data/logix/kld_text.txt`) được tự tính từ `Qwen3-1.7B-BF16.gguf`. Khi chạy `llama-bench` trên chính `Qwen3-1.7B-BF16.gguf` (3,21 GiB), GTX 1050 4 GB VRAM gặp `ErrorOutOfDeviceMemory` lúc cấp compute buffer 313 MiB nên bảng ladder đo hai bản có thể deploy trên GPU này là `Q4_K_M` và `Q8_0` (`llama-bench -p 512 -n 128 -r 5`, KLD 8 chunk so với BF16, 30 task tiếng Việt greedy so với `Q8_0`):

| Bản | GiB | `tg128` (t/s) | `pp512` (t/s) | mean KLD | top-1 % | PPL ratio | VN /30 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-1.7B-Q4_K_M` | 1.03 | **45.4 ± 1.7** | 310.9 ± 0.3 | 0.0187 | 90.54 | 1.0146 | 21/30 (70.0 %) | **QUA** |
| `Qwen3-1.7B-Q8_0` | 1.71 | **32.0 ± 1.0** | 313.1 ± 0.9 | 0.0013 | 96.91 | 1.0016 | 22/30 (73.3 %) | **QUA** |

**Nhận xét:**
- **Quant tăng tốc pha decode, không tăng tốc pha prefill:** từ `Q8_0` xuống `Q4_K_M`, tốc độ decode `tg128` tăng **+41,9 %** (từ `32.0` lên `45.4 t/s`) vì mỗi bước decode phải đọc lại toàn bộ trọng số (memory-bandwidth bound) và `Q4_K_M` nhỏ hơn khoảng 40 % dung lượng (từ `1.71` xuống `1.03 GiB`). Ngược lại, prefill `pp512` gần như đứng yên (`313.1` vs `310.9 t/s`, chênh < 1 %) vì prefill bị giới hạn bởi năng lực tính toán (compute-bound).
- **Cả hai bản đều QUA gate:** `Q4_K_M` đạt `mean KLD = 0.0187` (<= 0,05), `same-top = 90.54 %` (>= 88 %), và chỉ kém `Q8_0` đúng 1/30 câu tiếng Việt (tụt 3,33 điểm % <= 5 điểm %), đồng thời tiết kiệm khoảng 0,68 GiB VRAM quý giá trên GTX 1050 4 GB để dành cho KV cache nhiều slot. Do đó chọn **`Qwen3-1.7B-Q4_K_M.gguf`** đưa vào Task 4.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO và dự đoán trước khi đo:** SLO cố định **TTFT p95 <= 2 s**, **ITL <= 100 ms**, tải open-loop Poisson (`shared` prefix, đã warm-up đủ mọi slot để mỗi slot đều có sẵn `cache_n = 2986` token, `--n 20`, `--n-predict 32`, `ignore_eos=True`, cùng `seed=22`, `-c = 4096 * -np`). Dự đoán trước khi đo là `-np 2` sẽ dời knee cao hơn `-np 1`, còn `-np 4` bị nặng KV cache trên 4 GB VRAM nên ITL tăng và khó vượt `-np 2`.

**Kết quả đo thật** (`Qwen3-1.7B-Q4_K_M.gguf`, dải rate `0.25, 0.38, 0.50, 0.62, 0.75, 1.00, 1.25` req/s):

| `-np` | `-c` (KV f16) | `p95 TTFT` theo rate (0.25 / 0.38 / 0.50 / 0.62 / 0.75 / 1.00 / 1.25 req/s) | Knee TTFT (req/s) | ITL p50 (tải nhẹ tới cao) | Goodput max (req/s) |
|---:|---:|---|---:|---:|---:|
| **`1`** | 4096 (448 MiB) | **1.31 / 1.62 / 1.90** / 2.24 / 2.78 / 4.76 / 7.55 s | **0.5** (`0.50`) | **26 - 30 ms** | **0.537** (tại 0.62/s; tại knee: 0.462) |
| **`2`** | 8192 (896 MiB) | **1.36** / 2.21 / 2.04 / 2.20 / 2.30 / 3.98 / 6.37 s | **0.25** | **32 - 46 ms** | **0.568** (tại 0.75/s) |
| **`4`** | 16384 (1792 MiB) | **0.74 / 1.12 / 1.55** / 3.53 / 6.03 s | **0.5** *(chỉ tính TTFT; vỡ ITL từ 0.38/s)* | **81 - 160 ms** *(> 100 ms)* | **0.159** (tại 0.25/s) |

**Phân tích và đối chiếu dự đoán:**
- **Dự đoán `-np 2` thắng `-np 1` về knee là SAI trên GTX 1050 Mobile:** ở `-np 1`, đường `p95 TTFT` tăng mượt (`1.31`, `1.62`, `1.90 s`), giữ ổn định dưới SLO 2 s tới knee **0.50 req/s** với nhịp decode rất ổn định (**ITL p50 26-30 ms**, nhỏ hơn khoảng 3,5 lần so với SLO 100 ms). Khi nâng lên `-np 2`, hai slot chạy đồng thời chia sẻ băng thông và lõi tính của GTX 1050 nên mỗi bước decode chậm hơn (**ITL p50 tăng lên 32-46 ms**) và khi có cụm 2 request Poisson đến sát nhau, `p95 TTFT` chạm `2.21 s` ngay tại `0.38 req/s` (rồi `2.04 s` ở `0.50 req/s`, có răng cưa nhẹ do cỡ mẫu 20 request), kéo knee xuống **0.25 req/s** dù ở tải nặng hơn (`0.75-1.25 req/s`) `-np 2` có goodput đỉnh nhỉnh hơn chút (`0.568` vs `0.537 req/s`).
- **Cái giá chí mạng của `-np 4` trên GPU 4 GB VRAM (liên kết trực tiếp với Task 1):** với `-c 16384`, riêng KV cache `f16` đã tốn **1792 MiB**; cộng trọng số `Q4_K_M` và buffer tính toán, tổng VRAM dự kiến là **2898 MiB** trên 3617 MiB VRAM trống. Cơ chế tự fit bộ nhớ của `llama.cpp` (giữ biên 1024 MiB) buộc phải **đẩy 4/29 layer (362 MiB weights + 256 MiB KV cache) sang CPU** (chỉ còn 25/29 layer trên `Vulkan0`). Nhờ có 4 slot nhận request song song nên `p95 TTFT` ở mức thấp (`0.25-0.50 req/s`) vẫn <= 2 s (`0.74 / 1.12 / 1.55 s`), nhưng **nhịp decode sụp đổ**: `ITL p50` vọt lên **81 ms** (0.25/s), **101 ms** (0.38/s), **130 ms** (0.50/s) và **160 ms** (0.75/s), vi phạm SLO `ITL <= 100 ms` và làm goodput tụt xuống **0.159 req/s** (thấp hơn `-np 1` tới 3,4 lần). Điều này cho thấy chỉ nhìn `knee_rate` theo TTFT mà bỏ qua ITL và goodput sẽ dẫn đến quyết định sai hoàn toàn.

![Knee](../results/sweep.svg)

## Giới hạn

- **Model nhỏ hơn đề bài:** Do GTX 1050 Mobile chỉ có 4 GB VRAM, báo cáo dùng **Qwen3-1.7B** (tier `8gb`) thay cho Qwen3-8B của đề. Với 8B, mỗi token KV tốn 144 KiB thay vì 112 KiB và mỗi lượt prefill/decode nặng hơn nhiều lần, nên cả TTFT, knee và thứ tự tối ưu giữa các mức `-np` trên máy RAM/VRAM lớn hơn sẽ khác.
- **Điều kiện chạy trên laptop Windows 10:** Trong quá trình đo, hệ điều hành Windows DWM và tiến trình nền `LlamaApp` vẫn tiêu thụ một phần VRAM (còn khoảng 3,62 GiB trống trên GTX 1050 4 GB), ảnh hưởng trực tiếp tới ngưỡng tràn VRAM của `-np 4` và gây biến thiên nhỏ giữa các lần chạy (độ lệch chuẩn `tg128` khoảng ±1,0-1,7 t/s). Ngoài ra máy laptop nóng dần qua các bước đo dài.
- **Cỡ mẫu thống kê nhỏ ở Task 4:** Mỗi mức rate chỉ bắn **20 request** (p95 là giá trị lớn thứ 19/20), nên dễ xuất hiện răng cưa nhỏ quanh biên SLO (như `-np 2` có p95 `2.21 s` ở `0.38/s` nhưng `2.04 s` ở `0.50/s`); cần ít nhất 100-200 request/mức và khoảng thời gian dài hơn trước khi chốt capacity production.
- **Phạm vi đánh giá chất lượng ở Task 3:** KLD chỉ đo trên **8 chunk x 512 token** văn bản LogiX tổng hợp (`kld_text.txt`), và Cửa 3 chỉ gồm **30 task tiếng Việt** (chênh lệch ±1 câu tương đương ±3,33 điểm %, sát biên nhiễu thống kê). **Cửa 2 (context dài / needle-in-a-haystack ở 16k-32k)** chưa được đo trong buổi lab và bắt buộc phải bổ sung trước khi đưa lên production.
- **KV cache mặc định `f16` trong Task 4:** Nếu bật KV cache lượng tử hoá (`-ctk q8_0 -ctv q8_0 -fa on`, giảm KV ở `-np 4` từ 1792 MiB xuống 952 MiB), `-np 4` có thể không bị tràn 4 layer sang CPU nữa; đây là hướng tối ưu đáng thử tiếp theo kèm kiểm tra lại Cửa 1 KLD.
