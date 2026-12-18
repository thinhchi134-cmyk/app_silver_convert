# AERO OCR V2 — Quy tắc phát triển (Development Rules)

Trạng thái: ĐỀ XUẤT — chờ phê duyệt. Áp dụng cho mọi phase 00–11 trong
`MASTER_SPEC.md`. Vi phạm quy tắc nào phải được ghi vào `DECISION_LOG.md`
(trạng thái "deviation") trước khi merge; không có deviation ngầm.

## 1. Evidence integrity rules (bất biến)

1.1. **Nguồn bất biến.** Ảnh gốc, trang PDF gốc và EXIF không bao giờ bị sửa
   in-place. Mọi kết quả preprocessing là **derived evidence**, lưu tham chiếu
   (thuộc tính biến thể + hash), không ghi đè tài liệu gốc.

1.2. **Nhãn trạng thái text.** Mọi chuỗi text mang đúng một trong các nhãn:
   `observed` (đọc trực tiếp từ pixels), `verified` (đã qua verify có bằng
   chứng), `corrected` (có correction candidate + rationale + trước/sau),
   `inferred` (suy luận — recovery, ngữ cảnh), `unreadable` (phát hiện có vùng
   đáng lẽ có chữ nhưng không đọc được), `review_required` (mâu thuẫn/budget
   hết/không tự tin). Nhãn không được nâng cấp ngoài thứ tự
   observed → verified; inferred KHÔNG bao giờ thành observed. **Amendment 3
   (duyệt 18/12/2026):** visual recovery từ pixels ảnh gốc có thể được nâng
   lên `verified` sau evidence validation; context-only reconstruction luôn
   giữ `inferred`.

1.3. **Không mất dấu vết.** Mọi quyết định ghi `{stage, decided, evidence_ref,
   latency_ms, budget_spent}`. Text bị thay thế phải giữ bản trước
   (`*_before` / candidates) trong evidence pack — bài học D13: chuỗi edit
   chấp nhận từng bước được, nhưng phải truy được về pixels.

1.4. **Định danh model.** Mọi output của model mang model id + checkpoint
   version + adapter version. Không so sánh confidence giữa hai engine khi
   chưa qua hiệu chuẩn (xem Phase 07).

1.5. **Pixels tái sinh không phải bằng chứng.** Ảnh upscale/rectify/enhance
   không được dùng làm bằng chứng tồn tại chữ gốc; chữ chỉ `observed` khi đọc
   từ crop ở độ phân giải gốc hoặc scale đã ghi nhận.

1.6. **Evidence store append-only.** Evidence pack đóng gói theo hash; sửa
   sau khi đóng gói là lỗi contract.

## 2. Model isolation rules

2.1. Mọi detector/recognizer/verifier/LLM đi qua `ModelAdapter` interface
   (Phase 00): `describe() -> ModelCard` (tên, checkpoint, ngôn ngữ, charset,
   giới hạn đầu vào, thiết bị, license), `available() -> bool`, `run(evidence)
   -> list[Candidate]`. Adapter **trả candidates**, không mutate kết quả cuối.

2.2. Model mới không được gọi trực tiếp từ stage code; stage chỉ biết
   interface. Thay model = thêm adapter + benchmark, không sửa stage.

2.3. Model experimental (TrOCR, PARSeq, CRAFT, DBNet++, SigLIP) phải có cờ
   config riêng, mặc định TẮT, và không được vào đường production cho tới khi
   có kết quả benchmark trong repo (không fabricate số).

2.4. SigLIP (khi dùng) chỉ là **tín hiệu semantic routing**; không được dùng để
   từ chối ảnh chỉ vì dự đoán xác suất chữ thấp, không dùng để localize chữ.

2.5. LLM chỉ được **đề xuất** correction; không bao giờ ghi đè text đã
   `verified`/`observed` mà không qua gate evidence-based (reuse gate của
   `core/ai/ocr_diacritic.py` — AUDIT §5 "KEEP gates"). Protected tokens
   (tên, mã số, ngày, đơn vị, ký hiệu kỹ thuật) không được sửa trừ khi có
   bằng chứng ảnh độc lập.

2.6. Chấn thương đã biết phải giữ: không tự ý "sửa" spelling gốc của tài liệu
   (source typos là dữ liệu đúng).

## 3. Backward compatibility requirements

3.1. 4 seam công khai giữ nguyên chữ ký: `open_ocr(...)`, `ocr.image(path)`,
   `ocr.pdf_page(page)`, `ocr.pdf_image_retry(page)` (B1–B4 ARCHITECTURE §6).

3.2. Row schema tương thích: `page_number`, `section_title`, `content`,
   `provenance.stage in {ocr, emf_text, pdf_text, vlm}`, `bbox`,
   `coordinate_space`, `confidence`, `model` + field audit. Field V2 thêm
   (vd `provenance.aero`) phải là **additive**; consumer cũ bỏ qua được.

3.3. Giữ nguyên chuỗi coupling `"No OCR text passed the confidence filter."`
   trong detail khi empty-by-filter (B5) — sửa `.mjs` splitter là quyết định
   sản phẩm riêng, cần approval.

3.4. `content_no_marks` tương thích với `no_marks` (B6). Chunk shape
   `{chunk_no, page_number, content, content_no_marks?}` không đổi.

3.5. Hành vi lỗi: V2 không để exception escape khỏi `ocr.image`; map về
   `([], None, "OCR failed: <Type>", "METADATA_ONLY", False)` / `"PARTIAL"`
   đúng contract B4.

3.6. `checkpoint.json` settings phải round-trip được (B7); đổi tên CLI flag
   là breaking resume của job đang chạy — cấm trong V2 development.

3.7. Bundled runtime (`SILVER_BUNDLED_RUNTIME=1`) luôn Tesseract-only legacy
   (B9); V2 không ship vào bundle cho tới quyết định sản phẩm riêng.

3.8. Legacy OCR là **fallback suốt vòng đời V2**: mọi đường lỗi engine/thiếu
   checkpoint/cờ tắt/budget phải có đường về kết quả legacy tương đương hôm nay.

3.9. Không sửa module chuyển đổi không liên quan (chunking, export, UI ngoài
   widget OCR). Mọi touchpoint ngoài `core/aero/` phải liệt kê trong
   completion report của phase và được duyệt trước.

## 4. Dependency approval rules

4.1. **Không cài đặt, không nâng cấp, không tải model** trong lúc thiết kế
   hoặc khi một phase chưa được mở. Mọi dependency mới (package, checkpoint,
   model weights) cần: (a) đề xuất trong MASTER_SPEC phase tương ứng,
   (b) kiểm tra tương thích với môi trường hiện tại (Python 3.12.14 x64,
   paddleocr 3.7.0, paddlepaddle-gpu 3.2.2, torch 2.15.0+**cpu**, 3 phân phối
   OpenCV cùng tồn tại — AUDIT §6), (c) phê duyệt con người.

4.2. Không giả định mọi model cùng chạy được trong một tiến trình GPU: VRAM
   8 GB là trần đã biết; mỗi adapter phải ghi `ModelCard.resource` (VRAM ước
   tính, thiết bị bắt buộc) và engine pool phải có chính sách load/release.

4.3. Ràng buộc DLL đã biết: torch phải preload trước paddle (libiomp5md.dll —
   `paddle_engine.py:15-21`). Adapter nào kéo theo runtime mới (onnxruntime,
   transformers…) phải kiểm tra xung đột DLL/trong tiến trình trước khi bật.

4.4. Checkpoint mới: xác minh nguồn tải, license, kích thước, và cache ngoài
   repo (`data/`, gitignore) trước khi đưa vào adapter. Không commit weights.

4.5. Mỗi dependency được duyệt phải ghi vào `DECISION_LOG.md` kèm ngày, lý do,
   và điều kiện rollback.

## 5. Testing requirements

5.1. Suite hiện hữu (**215 tests**, `.venv-gpu -m unittest discover -s tests`)
   phải luôn xanh sau mọi thay đổi; đây là regression gate cứng.

5.2. Mỗi phase kèm unit test cho algorithm thuần (geometry, arbitration,
   budget) không cần model thật — dùng fake adapter (mẫu: `tests/test_pdf_recovery.py`
   mock-engine style, AUDIT §8.5).

5.3. Contract test cho seam: adapter V2 phải thỏa B1–B9; test với mock engine
   và với legacy engine thật.

5.4. Benchmark: mọi tuyên bố hiệu năng/độ chính xác phải đến từ
   `tools/bench_ocr.py` (harness 00b-3) trên cùng corpus + config, một biến
   đổi một lần (quy tắc A/B đã duyệt — memory `ab-test-one-variable`), artifact
   trong `data/benchmarks/` (gitignore, không commit dữ liệu khách hàng).

5.5. Không được báo cáo số đo mẫu (RSS sample, latency subset) như số đỉnh/
   toàn quyền; giữ nguyên quy ước đã ghi trong LEGACY_BASELINE.md §5.

5.6. GT phải do người xác minh; empty output không suy luận là "không có chữ"
   (ANNOTATION_FORMAT.md, OUTPUT_PROVENANCE.md).

5.7. Mỗi lần thêm adapter model thật: smoke test trên subset corpus có
   manifest + ghi kết quả vào PROGRESS.md, không tự phong là "validated".

## 6. Phase scope restrictions

6.1. Số hiệu phase 00–11 **đóng băng** theo MASTER_SPEC; không thêm/xóa/đổi
   thứ tự phase trong lúc triển khai (muốn đổi → sửa spec + approval).

6.2. Một phase chỉ được triển khai component của chính nó + foundation được
   chỉ định (controller foundation từ Phase 00). Không "tiện tay" làm phase sau.

6.3. Component **mandatory** và **experimental** phải tách cờ config; phase được
   coi là hoàn thành khi mandatory đạt acceptance criteria — experimental có
   thể chưa xong mà không chặn.

6.4. Không viết placeholder implementation để "có cho đủ"; stage chưa tới phase
   của nó không tồn tại trong code.

6.5. Không đổi hành vi legacy OCR trong suốt V2 development (chỉ thêm đường
   mới + adapter). Sửa legacy chỉ qua quyết định riêng có benchmark chứng minh.

## 7. Completion reporting requirements

7.1. Mỗi phase kết thúc bằng báo cáo cố định:
   - Những gì đã làm / không làm (so với spec mục 1–15 của phase);
   - Danh sách file thay đổi (bên ngoài `core/aero/` phải giải trình);
   - Kết quả test (suite xanh + test mới) và benchmark (nếu có) kèm đường dẫn
     artifact trong `data/benchmarks/`;
   - Dependency/checkpoint đã dùng (đối chiếu DECISION_LOG);
   - Deviation (nếu có) + lý do;
   - Điều mở đường cho phase sau / blocker còn lại.

7.2. Không tuyên bố "hoàn thành" khi acceptance criteria chưa chạy thật;
   không fabricate threshold, weight, hay kết quả model — threshold mới luôn
   bắt nguồn từ: legacy đã measure, benchmark trong repo, hoặc quyết định con
   người có ghi chú.

7.3. Cập nhật `PROGRESS.md` (trạng thái + blocker) và `DECISION_LOG.md`
   (quyết định đã xác nhận/chưa/chờ duyệt) trong cùng thay đổi với code.

7.4. Dữ liệu khách hàng (corpus `server test`, GT, artifact) không commit;
   manifest chứa hash được phép nếu DECISION_LOG ghi nhận đã duyệt privacy.
   **Amendment 7 (duyệt 18/12/2026):** persist ảnh khách hàng, crops và text
   trích xuất vào storage bền TẮT mặc định (`persist_content=false`) cho tới
   khi privacy & retention policy được duyệt (A11/O9); evidence mặc định là
   metadata-only (hash, metric, tham chiếu).