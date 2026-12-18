# Legacy OCR Baseline — trạng thái đóng băng trước OCR V2

Phase 00B.3 · Harness `00b-3` (`tools/bench_ocr.py`) · 215/215 test OK

Tài liệu này là **kế hoạch + kết quả ban đầu** của baseline OCR legacy. Mục tiêu:
có một bộ số tham chiếu tái lập được TRƯỚC khi bắt đầu OCR V2, để mọi cải tiến
sau này so sánh trên cùng cấu hình, cùng dataset, cùng metric.

**Trạng thái: CHƯA chạy baseline đầy đủ.** Mới chạy sanity-20 (mẫu 20/393 mục,
GPU). Các leg còn lại chờ phê duyệt — không tự ý chạy full-corpus.

## 1. Cấu hình baseline (đã xác minh khớp production)

Preset `gui-default` (= mặc định GUI, đối chiếu `core/processing/pipeline.py`,
`fill_silver.py`, `app/workers/processing_worker.py` — xem
`docs/ocr/LEGACY_OCR_AUDIT.md` §7 và `docs/ocr/BENCH_VERIFICATION_00B2.md`):

| Tham số | Giá trị |
|---|---|
| Engine | `open_ocr(mode, 0.85, ...)` seam `core/ocr/ocr_router.py:85` |
| Features | regions + ensemble + no_marks + hybrid (đúng giá trị GUI gửi) |
| Detector | PP-OCRv5_server_det |
| Recognizer | latin_PP-OCRv5_mobile_rec + ensemble PP-OCRv5_server_rec |
| Textline orient | PP-LCNet_x1_0_textline_ori |
| Retry Việt/Anh | VietOCR (CPU) + Tesseract vie+eng, ngưỡng 0.85 |
| min-confidence | 0.85 |
| Device | **cpu** (mặc định GUI) — leg GPU là override có chủ đích |

Mọi review pass (ensemble, hybrid, word_review, retry) đều nằm **bên trong**
`ocr.image()` — harness đo nguyên hệ thống, không đo từng model. Tầng output mà
harness thấy là **tầng 4 (Legacy OCR API output)**, không phải raw
detection/recognition — xem `docs/ocr/OUTPUT_PROVENANCE.md`.

Dataset: `C:/Users/thinh.nq/OneDrive - ACONS/Documents/silverextractor/server test`
— **393 ảnh** (bmp/emf/jpeg/jpg/png/tif/tiff/webp; `--include-pdf` tắt cho leg
này vì corpus không có PDF trong phạm vi sanity).

## 2. Các leg cần chạy (chờ phê duyệt)

Chạy từ thư mục gốc repo, môi trường `.venv-gpu`:

```bash
PY=.venv-gpu/Scripts/python.exe
SRC="C:/Users/thinh.nq/OneDrive - ACONS/Documents/silverextractor/server test"

# Leg 1 — CPU, cấu hình GUI mặc định, TOÀN BỘ corpus (leg chính của baseline)
$PY tools/bench_ocr.py run "$SRC" --name legacy-baseline-cpu --out data/benchmarks/legacy-baseline-cpu

# Leg 2 — GPU override (so sánh tài nguyên; CẤM trộn số với leg 1)
$PY tools/bench_ocr.py run "$SRC" --name legacy-baseline-gpu --out data/benchmarks/legacy-baseline-gpu --device gpu

# Leg 3 — accuracy: chỉ chạy được sau khi GT được người gán nhãn xong
#   (xem §4); chấm lại trên artifact có sẵn, không cần chạy OCR lại:
$PY tools/bench_ocr.py evaluate --run data/benchmarks/legacy-baseline-cpu --gt data/gt/<verified>.jsonl
```

Ghi chú leg:

- **Leg 1 là leg dài nhất**: OCR CPU chậm hơn GPU ~100× (đo ở Phase 00A trên
  cùng máy). Ước lượng từ sanity-20 GPU (warm mean ~4.5s/mục raster): GPU
  full-corpus ~30 phút; CPU ngoại suy **hàng chục giờ** — cần chạy nền và
  chấp nhận resume (harness resume được, có guard chống trộn kết quả).
- Leg 1 và leg 2 **không được resume vào artifact của nhau** (guard chặn tự
  động; khác device → exit 3).
- Trước khi chạy chính thức: commit/pin mã nguồn sạch — `environment.json` giờ
  ghi cả `git_head`, `git_status` (số file dirty), tên GPU và model checkpoints.
- Nếu chạy full-corpus có PDF: thêm `--include-pdf` (mặc định tắt) và chấp nhận
  chi phí render trang.

## 3. Kết quả sanity-20 (mẫu xác minh harness — KHÔNG phải baseline)

Run: `data/benchmarks/sanity-20/run` · preset gui-default · device **gpu** ·
20/393 mục, chọn tất định bằng `manifest.keys.json` (sha256 ghi trong
`run_config.json:selection`). Số liệu regenerate 18/12/2026 với harness
00b-3; dữ liệu per-item từ run gốc 00B.2.

| Chỉ số | Giá trị |
|---|---|
| Thành công / lỗi | 20 / 0 |
| Empty output | 6 (30%) — **chưa phân biệt được "không có chữ" vs "bị lọc"** |
| Latency overall (s) | mean 4.802 · median 3.036 · p90 10.665 · p95 11.42 (n=20) |
| Latency warm (s) | mean 4.454 · median 2.494 · p95 26.132 (n=19) |
| Latency raster_ocr (s) | mean 6.402 · median 4.242 · p95 26.132 (n=15) |
| Latency native_text EMF (s) | mean 0.002 (n=5) — không qua OCR raster |
| GPU peak (run gốc) | max_allocated 3325.7 MB · max_reserved 5372.6 MB (RTX A1000 8GB) |
| RSS | cực đại mẫu per-item 2429.3 MB (KHÔNG phải đỉnh tiến trình — xem §5) |
| Accuracy | **null — chưa có GT** (không phải 0 lỗi) |

Chi tiết 6 mục empty-output + bằng chứng quan sát được (kích thước, định dạng,
latency): `data/benchmarks/sanity-20/run/empty_output_analysis.json` (lệnh
`investigate`). Seam công khai không kết luận được nguyên nhân — cần người xác
minh ảnh gốc (đã đưa vào `gt_draft.jsonl` với `priority: "empty_output"`, 20
bản nháp, mục rỗng xếp đầu file).

### Về p95 warm > p95 overall

Warm p95 (26.132s = max, n=19) lớn hơn overall p95 (11.42s, n=20) là **artifact
mẫu nhỏ của quy ước nearest-rank** (chỉ số `ceil(q·n)−1`): với n=19, p95 rơi
đúng vào phần tử lớn nhất. Đây KHÔNG phải lỗi đo và KHÔNG đổi cách tính percentile
— ghi lại ở đây để lần sau ai thấy số "nghịch lý" cũng biết nguyên nhân
(`latency_note`/`category_note` trong `metrics.json` cũng ghi rõ).

## 4. Accuracy — việc còn lại (chặn leg 3)

1. `scaffold --run <run>` đã sinh `gt_draft.jsonl` (20 mục, mục empty trước).
2. **Người gán nhãn** đối chiếu từng ảnh gốc: điền `transcription` nguyên văn,
   `text_presence` (has_text/no_text), `protected_terms`, box/polygon nếu cần.
   Quy trình + quy tắc validator: `docs/ocr/ANNOTATION_FORMAT.md` §2–§5.
3. `validate --gt ... --images-root ...` phải sạch issue.
4. Khi đó mới có: CER (có/không dấu), WER, exact match, protected-term recall,
   detection P/R (IoU ≥ 0.5), và **text-presence** (TP/FP/FN/TN, FPR trên ảnh
   không chữ, empty-output rate trên ảnh có chữ).
5. Ref rỗng → CER/WER null cho mục đó, không bao giờ là 0.

## 5. Hạn chế đã biết (không được vượt qua khi báo cáo)

- **Peak RAM tiến trình không đọc được** trên máy này (psapi `GetProcessMemoryInfo`
  trả lỗi 122 với mọi loại handle) → chỉ có `observed_max_rss_mb` = cực đại các
  mẫu per-item; mẫu thưa hơn đỉnh thật. Không báo cáo mẫu RSS như đỉnh tiến trình.
- **VRAM per-process của nvidia-smi trả `[N/A]`** trên driver này → chỉ dùng số
  `max_*` do paddle tự ghi trong tiến trình chạy inference.
- `engine_init` (nạp model) là Cold-start **của từng tiến trình**, dao động
  (18.5–25.4s quan sát được), nằm riêng khỏi latency từng mục; resume-refresh
  0 mục sẽ ghi lại `engine_init` của tiến trình refresh (số per-item không đổi).
- Memory/GPU chỉ hợp lệ trong tiến trình chạy OCR; resume 0 mục giữ nguyên khối
  memory cũ (harness đã tự bảo toàn; `metrics.json` của sanity-20 được phục hồi
  số GPU run gốc có ghi chú nguồn).
- Empty output không suy nguyên nhân được từ tầng 4 (`OUTPUT_PROVENANCE.md` §2).
- Phân loại mục empty-output theo đuôi tệp (.emf → native) là **suy luận**, ghi
  rõ trong `metrics.json:category_note`.
- Percentile nearest-rank với n nhỏ (như sanity-20) không ước lượng đuôi phân
  phối tốt — chỉ full-corpus (n=393) mới có p95 có ý nghĩa.
- GT sanity-20 chưa được người xác minh → mọi con số accuracy hiện tại là null.

## 6. Câu hỏi accuracy chưa giải quyết

- 6/20 mục empty-output trên sanity: có thật bao nhiêu ảnh trong corpus không
  chữ (đúng kỳ vọng với ảnh chụp công trình/hiện trạng)? Need `text_presence`
  annotations trước khi kết luận.
- brotex.jpg (10503×5904, 26.1s, empty): downsampling tới tile có làm mất chữ
  trên bản vẽ mật độ cao không? Cần người soi ảnh gốc.
- CER không dấu đang là biến chính để đánh giá "nhan sắc" nội dung tiếng Việt
  (bỏ dấu vẫn so được); CER có dấu đo chất lượng dấu — cả hai phải báo cáo cùng
  nhau, không chọn một.
- Detection P/R chỉ có nghĩa khi GT có box/polygon — hiện chưa mục nào được
  gán box; leg accuracy đầu tiên nên ưu tiên transcription + text presence.