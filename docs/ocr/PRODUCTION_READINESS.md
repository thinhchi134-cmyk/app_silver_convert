# Production Readiness — AERO (V2) seam tích hợp

Phase 11 (C39, 18/12/2026). Tài liệu này mô tả trạng thái SẴN SÀNG/SẴN SÀNG-CÓ-ĐIỀU-KIỆN
của đường OCR AERO trong app Silver Extract, hợp đồng seam giữ nguyên, và những gì
còn chờ phê duyệt trước khi bật mặc định. Mọi số liệu trong đây là quan sát từ smoke
run 1 ảnh — KHÔNG phải benchmark; benchmark thật chạy bằng `tools/aero_bench.py`
và chỉ được kết luận khi có GT verify.

## 1. Trạng thái mặc định

| Hạng mục | Giá trị mặc định | Bật bằng |
|---|---|---|
| Engine OCR production | **Legacy** (Paddle/Tesseract qua `open_ocr`) | — |
| AERO (V2) | **TẮT** | `SILVER_AERO_ENABLED=1` (env) hoặc checkbox "OCR engine AERO" trong GUI / `--aero` trong pipeline |
| Language routing (C37) | TẮT | `SILVER_AERO_LANGUAGE_ROUTING=1` |
| Deskew-first (C38) | BẬT (2.0°) | `SILVER_AERO_NO_DESKEW=1` để tắt |
| Bundled runtime | **Không bao giờ V2** (B9) | `SILVER_BUNDLED_RUNTIME=1` ép legacy, ghi đè mọi cờ |

Precedence flag: **bundled > kill-switch > stage flags > defaults**
(`core/aero/compat.py::resolve_flags`).

## 2. Hợp đồng seam (B1–B9, MASTER_SPEC §7)

- B1: chữ ký `open_ocr(mode, minimum, device, *, tesseract_path,
  tesseract_languages, ensemble, regions, no_marks)` không đổi; wiring duy nhất
  nằm cuối hàm (lazy import, env-gated).
- B2: row schema legacy `{page_number, section_title:"OCR", content,
  provenance{stage:"ocr", model, confidence, bbox, coordinate_space}}`; row V2
  additionally mang `provenance.aero {state, content_hash, evidence_ref}`.
  Parity filter giống legacy: `confidence < minimum` hoặc không có ký tự alnum
  ⇒ drop (RowMapper).
- B3: seam PDF `pdf_page`/`pdf_image_retry` — adapter delegate legacy trong
  phase này (coordinate space `pdf_pixels_216dpi` do legacy giữ nguyên quyền).
- B4: adapter KHÔNG raise — V2 lỗi từng ảnh ⇒ fallback legacy per-image +
  event in-process; legacy cũng lỗi ⇒ raise để `image_reader.read` map về shape
  `([], None, '... OCR failed: <Type>.', 'METADATA_ONLY', False)`.
- B5: rows rỗng-by-filter ⇒ `image_reader.read` phát hành đúng chuỗi
  "No OCR text passed the confidence filter." như cũ (adapter chỉ trả [] đúng
  cách, không tự chế chuỗi mới).
- B6: `content_no_marks` khi `no_marks` qua hàm bỏ dấu inject từ wiring.
- B7: cấu hình V2 round-trip qua `checkpoint.json` bằng cờ bool đơn giản
  (`settings.aero`) — serialize được, deterministic (options suy ra từ flags).
- B8: adapter/run_ocr KHÔNG phát progress event mới lên stdout pipeline
  (events là list in-process; `run_ocr` không in gì ra stdout).
- B9: bundled runtime không bao giờ dùng V2.
- Isolation: `core/aero` không import legacy; legacy chỉ được chạm AERO tại
  ĐÚNG MỘT điểm (`core/ocr/ocr_router.py`, allowlist trong IsolationTests,
  bắt buộc lazy + env-gated bằng test AST riêng).

## 3. Rollback

Không cần thay code: đặt `SILVER_AERO_ENABLED` khác `"1"` (hoặc gỡ biến) là
`build_compat_ocr` trả lại object legacy NGUYÊN BẢN (identity test có trong
`tests/test_aero_integration.py`). GUI: bỏ checkbox. Pipeline: bỏ `--aero`.

## 4. Privacy

- `AeroConfig.persist_content = False` mặc định (Amendment 7) — adapter không
  bao giờ bật; evidence pack metadata-only.
- Event của adapter chỉ là metadata in-process (kind/image/state/counts);
  không ghi nội dung text ra đĩa (test `test_events_do_not_carry_text_content`,
  `test_no_disk_writes`).
- `provenance.aero.content_hash` cho phép đối chiếu mutation mà không cần lưu
  nội dung.

## 5. Observations từ smoke run (1 ảnh — KHÔNG kết luận benchmark)

`tools/aero_bench.py run <thư-mục> --limit 1 --passes 1` trên ảnh hiện trường
(17/12–18/12/2026):

- Legacy: 4 dòng, 59 ký tự, cold 6.4s, RSS delta ~50MB.
- AERO: 8 dòng, 119 ký tự, cold 4.4s, RSS delta ~851MB, 0 fallback.
- RSS delta lớn của AERO là do nạp thêm pipeline models (det+rec adapters) —
  đây là chi phí bộ nhớ cần cân nhắc trước khi bật mặc định trên máy tài vụ.

Kết luận accuracy CHƯA THỂ đưa ra: chưa có GT verify cho corpus này
(`evaluate --gt` sẽ tính CER/WER/exact-match khi có).

## 6. Limitations đã biết (ghi rõ, không che)

1. **PDF**: seam `pdf_page`/`pdf_image_retry` của adapter delegate legacy —
   V2 chỉ áp cho ảnh raster. V2-for-PDF cần array seam ở detect/preprocess.
2. **EMF**: delegate legacy (V2 không xử lý vector native).
3. **Mutation guard**: mới ở mức PHÁT HIỆN (`audit_aero_rows`); hook chặn/ghi
   tại `fill_silver` (X2/A6/P10) là touchpoint ngoài, chờ duyệt.
4. **Page-level deskew** (residual ảnh nghiêng C38 — det gộp dòng): cần cùng
   array seam, chờ duyệt.
5. **Chưa bật mặc định**: cần A/B sign-off (baseline legs A2 + GT annotation
   A3) trước khi chuyển production sang V2.

## 7. Verify (lệnh chính xác)

```bash
# suite AERO (326 test tại C39)
.venv-gpu/Scripts/python.exe -m unittest tests.test_aero_textutil \
  tests.test_aero_recognition tests.test_aero_rec_adapters tests.test_aero_rec_stage \
  tests.test_aero_verify_gates tests.test_aero_verify_stage tests.test_aero_recovery \
  tests.test_aero_layout tests.test_aero_controller_full tests.test_aero_controller \
  tests.test_aero_language_routing tests.test_aero_integration

# seam tích hợp + isolation riêng
.venv-gpu/Scripts/python.exe -m unittest tests.test_aero_integration \
  tests.test_aero_controller.IsolationTests

# bench A/B (operator chạy trên corpus của mình; thêm --gt khi có GT verify)
.venv-gpu/Scripts/python.exe tools/aero_bench.py run <thu-muc-anh> --passes 2
.venv-gpu/Scripts/python.exe tools/aero_bench.py evaluate --run <out-dir> --gt <gt.jsonl>

# opt-in qua pipeline (--aero tự set SILVER_AERO_ENABLED cho subprocess OCR)
.venv-gpu/Scripts/python.exe -m core.processing.pipeline \
  --raw-root <nguon> --output <ket-qua> --template <template.jsonl> --aero
```

## 8. Danh sách chờ operator phê duyệt

1. A/B sign-off để bật V2 mặc định (sau A2 baseline legs + A3 GT).
2. Hook mutation guard tại `fill_silver` (X2/A6/P10).
3. Array seam detect/preprocess → mở khóa V2-for-PDF và page-level deskew.
4. Review các phase 08/09/10 + C37/C38 (đang chờ từ trước).