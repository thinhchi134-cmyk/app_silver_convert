# Legacy OCR Subsystem Audit (Phase 00A)

Date: 2026-12-18 · Branch: `feature/ocr-v2` (HEAD `1aab7e4` "Checkpoint before OCR V2 development")
Scope: analysis only. No source, configuration, or dependency was modified for this audit.
Evidence levels: **[verified]** = read directly from source / executed in this repo; **[risk]** = plausible failure mode inferred from code; **[assumption]** = not verifiable from the repo alone.

---

## 1. Current OCR architecture

The OCR subsystem is not a standalone module: it is a pipeline of opt-in passes woven through the generic
file-conversion flow. Four layers exist:

```
L0  Orchestration     core/processing/pipeline.py (job runner, subprocess CLI)
                      app/ (PySide6 UI -> processing_worker.py env flags)
L1  Routing           core/ocr/ocr_router.py  (OCR facade, tiling, pass scheduling)
L2  Engines           core/ocr/paddle_engine.py (PaddleOCR 3.x)
                      core/ocr/tesseract_engine.py (Tesseract CLI subprocess)
                      GoogleReader (Cloud Vision, dormant), hybrid VietOCR (core/ocr/hybrid_review.py)
L3  Correction/review core/ocr/{ensemble,regions,region_merge,drawing,line_review,word_review,
                      phrase_review,content_review,retry_small,vietnamese_retry,deskew,enhance_region,emf_text}
                      core/ai/ocr_diacritic.py (LLM diacritic/missing-char), core/ai/vlm_reader.py (VLM)
                      core/processing/text_correction.py + correction_rules.py + correction_dictionary.json
```

Key structural facts **[verified]**:

- The public facade is `open_ocr(...)` in `core/ocr/ocr_router.py:85`, returning an `OCR` object
  (`ocr_router.py:148`) with three public entry methods: `image(path)`, `pdf_page(page)`, `pdf_image_retry(page)`.
- `core/ocr/__init__.py` is empty (0 lines) — there is no package-level API; every consumer imports submodules directly.
- Behavior is configured through a mix of CLI flags (`--ocr`, `--ocr-device`, `--ocr-min-confidence`,
  `--tesseract-path`, `--tesseract-languages`), keyword args (`ensemble=`, `regions=`, `no_marks=`), and
  **environment variables** (`SILVER_OCR_REGIONS`, `SILVER_OCR_ENSEMBLE`, `SILVER_OCR_NO_MARKS`,
  `SILVER_HYBRID_OCR`, `SILVER_VIETOCR_WEIGHTS`, `SILVER_OCR_LLM_DIACRITIC/_MODEL/_LIMIT/_AUDIT`).
  The GUI worker injects the env flags unconditionally (`app/workers/processing_worker.py:24-27`).
- Two parallel deployment shapes exist: the dev pipeline (`.venv-gpu`, PaddleOCR enabled) and a bundled
  runtime (`SILVER_BUNDLED_RUNTIME=1`, `main.py:14`) where only Tesseract OCR is allowed
  (`core/processing/pipeline.py:488-495`).
- A third, frozen copy of the whole tree exists at `pipeline/build/lib/` (setuptools build artifact,
  89 files tracked in git, last updated in commit `4ee64ce`). Its `ocr_router.py` differs from the live
  one by 272 diff lines and it contains only 3 OCR modules — no ensemble/regions/deskew. Nothing imports
  from it at runtime; it is dead weight that drifts silently.

## 2. Current execution flow

### 2.1 Image path (main OCR flow)

```
app/main_window.py:228  -> ProcessingWorker.start (QProcess: python -m core.processing.pipeline)
core/processing/pipeline.py:462 process_batch
  -> subprocess: python -m silver_transfer run --ocr paddle --ocr-device <cpu|gpu>
                     [--tesseract-path ...]  (env: SILVER_OCR_REGIONS/ENSEMBLE/NO_MARKS/HYBRID=1,
                                              SILVER_OCR_LLM_* when --llm-diacritic)
pipeline/silver_transfer/cli.py:69 run() -> invoke("fill", fill_silver.main)
pipeline/silver_transfer/fill_silver.py:85 open_ocr(...)          [single OCR object for the batch]
  per record -> core/readers/registry.py:72 extract(path, ocr)
    image ext -> core/readers/image_reader.py:35 read(path, ext, ocr)
      ocr.image(path):
        ocr_router.py:329 OCR.image
          .emf            -> core/ocr/emf_text.py native_lines (vector text, no OCR)
          PIL open + EXIF transpose; DecompressionBomb -> pyvips fallback (ocr_router.py:354)
          if regions:  OCR._region_pass (ocr_router.py:181)
                        full-res tile pass (chunks) + regions.detect_blocks (downscaled scan,
                        union-find grouping, padding) + per-block enhance + re-read + dedupe
          else:        OCR.chunks (ocr_router.py:238) 2400px tiles / 2160 stride:
                        for each reader (Paddle, [Google]):
                          read tile
                          retry_small.recover      (small tiles <=480px, rotation consensus)
                          line_review.vertical_lines + review_lines (Tesseract second pass)
                          drawing.enhance          (top-left tile only, engineering drawings)
                        accept by confidence >= min, bbox validity, alnum check
                        dedupe via overlaps()
          if pdf_reader and minimum <= .85:
            vietnamese_retry.review  (GAPS regex re-read, price-cell recovery)
            content_review.review_content (accent_vote, tilted_consensus, vowel_retry, table_labels)
            word_review.review_words + reading_order (word votes, adjacent reorder)
          OCR._finish_image:
            ensemble.review_ensemble  (3-engine per-line re-read + voting + TERMS dictionary fix)
            hybrid_review.HybridReview.review (VietOCR/Tesseract per line, env-gated)
            region_merge.merge_regions (token+position dedupe)
            _export_rows (content_no_marks when no_marks)
      optional LLM: image_reader._llm_fixer -> core/ai/ocr_diacritic.fix_image
                    (diacritic pass -> inspect pass -> missing-char pass with VLM crop votes)
      returns (chunks, None, detail, status, complete)
  fill_silver: r['chunks'] = split_chunks(chunks) (content_cleaner.split_text, MAX_CHUNK_CHARS=1000)
post-batch (pipeline.py:498-623): text proofread (LLM), optional vlm_reader enrich, font agents,
  file_describe, semantic_review, separate_image_ocr_details (strips OCR provenance into
  ocr_review.jsonl), export_clean_content -> silver_content.jsonl,
  split_image_ocr_results.mjs (splits batch into anh-ocr / anh-khong-ocr / can-kiem-tra parts)
```

### 2.2 PDF/XPS path

`core/readers/pdf_reader.py:140 read()` — per page: embedded text quality checks
(control chars, U+FFFD, missing ToUnicode, invisible text layer) → legacy font recovery
(`pdf_glyphs.recover`) → OCR fallback via `_ocr_candidate` (pdf_reader.py:59), which tries
`ocr.pdf_page` (3x render, tiled, coordinate space `pdf_pixels_216dpi`) and/or `ocr.pdf_image_retry`
(single downscaled render, then bbox rescaled back — `ocr_router.py:380`), keeps the result with more
text, applies minimum-quality gates, and flags dates for review.

### 2.3 Output row schema (de facto)

```json
{"page_number": int|null, "section_title": "OCR"|"EMF"|...,
 "content": str, ("content_no_marks": str when no_marks),
 "provenance": {"stage": "ocr"|"emf_text"|"pdf_text"|"vlm", "model": str,
   "confidence": float, "bbox": [x1,y1,x2,y2], "coordinate_space": "image_pixels|pdf_pixels_216dpi|emf_device",
   "text_polygon": [[x,y],...], "needs_review": bool,
   "first_pass_text"/"ensemble_before"/"llm_before"/"hybrid_before"/"before_word_review": str,
   "ensemble_candidates": [...], "ensemble_support": {...}, "ensemble_flag": str,
   "ocr_retry": "rotation_consensus|vietnamese_line|price_cell|word_votes|accent_consensus|
                 tilted_consensus|vowel_retry|table_label|drawing_crop|vertical_votes",
   "deskew_angle", "small_text_retry", "llm_mark_conflict", ...}}
```

`chunk_no` is assigned later by `split_chunks`. `schemas/output.schema.json` only requires
`chunks: array of objects` — the row schema above is informal. **[verified]**

## 3. OCR component inventory

| Component | File:lines | Role | Status |
|---|---|---|---|
| `open_ocr` / `OCR` facade | `core/ocr/ocr_router.py:85,148` | engine selection, tiling, pass scheduling, output rows | Implemented |
| `OCR.chunks` | `ocr_router.py:238-327` | tiled read + inline retry/review passes | Implemented (overloaded) |
| `OCR._region_pass` | `ocr_router.py:181-236` | block detection + per-block re-read | Implemented |
| `OCR.image` / `pdf_page` / `pdf_image_retry` | `ocr_router.py:329-400` | entry points, pyvips bomb fallback, PDF scaling | Implemented |
| `PaddleReader` | `core/ocr/paddle_engine.py:10` | PaddleOCR 3.x det+rec, PNG temp-file per read | Implemented |
| `TesseractReader` | `core/ocr/tesseract_engine.py:25` | Tesseract CLI, TSV line parsing, per-word→line aggregation | Implemented |
| `find_tesseract` | `tesseract_engine.py:12` | PATH + Program Files discovery | Implemented |
| `GoogleReader` | `ocr_router.py:54` | Cloud Vision document text detection | Implemented but **dormant** (dependency absent, no credential path) |
| `ensemble_readers` / `review_ensemble` / `merge_line` | `core/ocr/ensemble.py:281,211,110` | 3-engine (mobile/server/tesseract) per-line voting | Implemented |
| `_dictionary_fix` + `TERMS` | `ensemble.py:79,28` | mark-only dictionary repair on merged lines | Implemented |
| `detect_blocks` / `group_boxes` | `core/ocr/regions.py:99,38` | downscaled detection → union-find blocks | Implemented |
| `merge_regions` | `core/ocr/region_merge.py:39` | token+position dedupe grid | Implemented |
| `enhance` / `text_scale` / `sharpen` | `core/ocr/enhance_region.py` | upscale to ~48px text height; `sharpen` is now a no-op stub (color convert only) | Partially implemented (deliberate revert of autocontrast+unsharp, comment dated 17/12) |
| `rectify_line` | `core/ocr/deskew.py:7` | quadrilateral deskew of a line crop | Implemented |
| `review_lines` / `vertical_lines` | `core/ocr/line_review.py:22,93` | Tesseract second pass on suspicious lines, margin annotations | Implemented |
| `review_words` / `merge` / `reading_order` | `core/ocr/word_review.py:78,35,117` | word-level voting, vowel insertion, adjacent reorder | Implemented (order only for ≤80 rows) |
| `review_content` / `accent_vote` / `table_labels` | `core/ocr/content_review.py:63,11,135` | accent consensus, tilted-text consensus, price-table labels | Implemented |
| `review` / price-cell recovery | `core/ocr/vietnamese_retry.py:17` | GAPS-regex-driven re-read + price cells | Implemented |
| `recover` | `core/ocr/retry_small.py:7` | rotation/scale consensus for tiny images | Implemented |
| `complete` + `PHRASES` | `core/ocr/phrase_review.py:42,9` | phrase completion for final OCR text | Implemented |
| `enhance` / `identify` / `copies` | `core/ocr/drawing.py:96,38,63` | engineering-drawing re-recognition incl. private PaddleX rec-model access | Implemented (private-API coupled) |
| `native_lines` | `core/ocr/emf_text.py:6` | literal Unicode EMF record parser | Implemented |
| `HybridReview` | `core/ocr/hybrid_review.py:48` | VietOCR (vie) + Tesseract (eng) per-line review | Implemented, env-gated; VietOCR installed in `.venv-gpu` **[verified]** |
| `DiacriticFixer` / `fix_image` | `core/ai/ocr_diacritic.py:195,370` | 2-pass LLM diacritic + missing-char with safety gates | Implemented |
| `vlm_reader` | `core/ai/vlm_reader.py` | image description, OCR-quality rating, ≤3 corrections | Implemented |
| `text_correction` | `core/processing/text_correction.py` | mojibake/font repair + OCR-stage context repair (`_context_repair`, :443) | Implemented |
| `correction_rules` | `core/processing/correction_rules.py` | `technical_match`, weighted edit `distance`, `suggestions` | Implemented |
| `correction_dictionary.json` | `core/processing/` (114 lines) | `terms` + `verified_exceptions` | Implemented |
| `separate_image_ocr_details` / `export_clean_content` | `core/processing/ocr_review.py` | provenance stripping for delivery | Implemented |
| SigLIP2 image/text search | `pipeline/silver_transfer/search_silver.py` | embedding index prototype (not OCR recognition) | Partially implemented; `transformers` NOT installed in either venv **[verified]** |
| Image classification | — | only via VLM (`vlm_reader` KINDS enum) and `font_detect.classify`; **no dedicated image classifier in the OCR path** | Missing |
| SigLIP in OCR path | — | none; SigLIP2 exists only in the search-index prototype | Missing (in OCR scope) |

## 4. Technical debt findings

Each item: evidence **[verified]** unless marked **[risk]**.

### D1. Duplicated "Vietnamese skeleton" normalizers (5+ variants)
- `line_review.plain` (`line_review.py:10`), `ensemble.plain_word` (`ensemble.py:46`),
  `hybrid_review._plain` (`hybrid_review.py:7`), `ocr_diacritic.fold` (`ocr_diacritic.py:62`),
  `vlm_reader.normalized_ocr` (`vlm_reader.py:125`), `correction_rules._base` (`correction_rules.py:36`).
  All implement NFD + strip-combining + đ→d with subtle differences (case handling, digit retention,
  alpha-only filters). Divergence between gates built on different variants is a latent correctness bug. **[risk]**

### D2. Duplicated crop→enlarge→pad→Tesseract-psm7 pattern (6 copies)
Near-identical blocks in `vietnamese_retry.py:31-34`, `word_review.py:99-108`,
`content_review.py:105-111`, `drawing.py:82-93` and `drawing.py:134-140`, `line_review.py:61-69`,
`ensemble.py:246-250` (via readers). Same idea (grayscale, resize to 40–88px height, white border
15–24px, psm 7, vie), six hand-tuned parameter sets. Any preprocessing improvement must be made 6 times.

### D3. Two parallel dictionary-correction systems
`ensemble._dictionary_fix` uses `correction_rules.suggestions` with an inline `TERMS` frozenset
(`ensemble.py:28-38`); `text_correction.py` uses the same `suggestions()` with
`correction_dictionary.json:terms` (`text_correction.py:122-123`) plus its own `_context_repair`
regexes (`Ca đi`→`Cửa đi` etc., `text_correction.py:447-453`) and `_KNOWN_DAMAGE`
(`verified_exceptions`). Term lists overlap but are maintained separately; the ensemble TERMS list has
an explicit regression history in comments (batch 30, 17/12/2026: 10/19 "sửa" regressions).

### D4. Three stacked dedupe layers with different semantics
`OCR.chunks` dedupes by casefolded-text + `overlaps()` (`ocr_router.py:140,315-320`);
`region_merge.merge_regions` dedupes by token stream + same-line geometry (`region_merge.py:39`);
`_region_pass` dedupes again internally (`ocr_router.py:224-228`). Each layer encodes different
thresholds (0.5 overlap vs 0.85 same-line vs exact casefold key). **[risk]** of dropping legitimately
repeated short labels or keeping duplicates when geometry and text disagree.

### D5. God-method with 6 interleaved optional passes
`OCR.chunks` (`ocr_router.py:238-327`, ~90 lines) inlines tiling, reader fallback, small-image retry,
vertical/line review, drawing enhancement, confidence filtering, coordinate mapping, dedupe, and
merge. Pass order and conditions are positional (`if page is None and isinstance(reader, PaddleReader)
and max(tile.size) <= 480` …). Adding or reordering a pass requires editing this method. This is the
primary reason the subsystem feels "multiple modifications woven together".

### D6. Private PaddleX API coupling
`drawing.py:102-104` and `content_review.py:67-68` reach into
`reader.model.paddlex_pipeline._pipeline.text_rec_model` and call `rec(...)` with raw numpy arrays.
This is undocumented PaddleX internals; a paddleocr upgrade (currently `3.7.0` while pyproject allows
`>=3.3,<4`) can silently break both passes (they degrade via `rec is None` guards, i.e. silently stop
firing). **[risk]**

### D7. Hardcoded domain vocabulary and thresholds
- `drawing.TERMS` (`drawing.py:34`) — 8 project-specific phrases ("BỘ LÒ XO CUỐN", "LƯỚI NHỰA XẾP"…)
  in generic code; also imported by `core/ai/ocr_diacritic.py:28` (`_KNOWN_GOOD`).
- `vietnamese_retry.GAPS` (`vietnamese_retry.py:8`) — regex of misspellings observed on specific files.
- Magic numbers everywhere: `TILE=2400/STRIDE=2160/PDF_SCALE=3` (`ocr_router.py:19-21`), minimum
  confidence 0.85 default in 4 places (`ocr_router.py:29`, `pipeline.py:799`,
  `tools/test_ocr_folder.py:36`, plus `0.85`-conditional review at `ocr_router.py:342`),
  similarity/vote thresholds 0.5–0.95 in every review module, ensemble tie order
  (`ensemble.py:43`), regions constants (`regions.py:11-18`), `enhance_region` 48px target,
  `word_review` heights (40,64,84). None are centralized or configurable.

### D8. Excessive coupling / implicit interfaces
- `open_ocr` mutates the returned object after construction (`ocr.no_marks`, `ocr.regions`,
  `ocr.ensemble_readers`, `ocr.hybrid` — `ocr_router.py:102-130`); behavior depends on attribute
  presence checked elsewhere (`getattr(reader, "minimum", self.minimum)` at `ocr_router.py:272,285`).
- `pdf_reader._ocr_candidate` duck-types `pdf_image_retry` via `getattr` (`pdf_reader.py:65`).
- `image_reader` keeps a module-global LLM fixer singleton with a process-wide "broken" latch
  (`image_reader.py:7-32`) — one transient Ollama error disables LLM post-processing for the whole run.
- `core/ai/ocr_diacritic` imports `TERMS` from `core/ocr/drawing` — AI layer depends on an OCR
  module's domain constants; removing/renaming drawing.TERMS breaks the LLM gates.
- Config arrives via env vars that the GUI sets globally for the subprocess
  (`processing_worker.py:24-27`), invisible to `open_ocr`'s signature and to `--help`.

### D9. Coordinate-transform fragility
- `pdf_image_retry` re-renders at a variable `scale = min(2, 2600/max_dim)` then rescales bbox and
  polygons back by `PDF_SCALE/scale` with independent per-coordinate rounding
  (`ocr_router.py:382-399`); polygon points can drift ±1px and claim `pdf_pixels_216dpi`. **[risk]**
- `_region_pass` truncates with `int(x/scale)` (`ocr_router.py:222-223`) while polygons use `round`
  (line 233) — inconsistent rounding between bbox and polygon of the same reading.
- `retry_small.recover` maps boxes back through a hand-written per-angle table
  (`retry_small.py:26-29`); `line_review._map_margin` derives margin boxes by formula
  (`line_review.py:112`). Both are correct-by-inspection only; unit tests cover some cases
  (`tests/test_line_review.py`) but not all angle×scale combinations. **[risk]**
- Deskew deliberately keeps the original bbox while content comes from a rectified crop
  (`deskew.py:20` comment) — correct, but downstream consumers of `bbox` must know this convention;
  nothing in the schema documents it.

### D10. Silent exception handling / swallowed degradation
- 10+ `except (OSError, ValueError, RuntimeError, subprocess.SubprocessError)` blocks in
  `ocr_router.py` (lines 114, 129, 170, 176, 191, 211, 249, 266, 279, 311, 351) convert pass failures
  into `warnings.warn` + skip, and permanently disable the failed pass
  (`self.ensemble_readers = None`, `self.hybrid = None`). A user can never tell from output.jsonl
  alone that ensemble/hybrid silently stopped mid-job (warnings go to stderr/log only).
- `ensemble.review_ensemble:253-256` skips an engine on exception without recording which engine
  failed; voting then proceeds with fewer candidates and may reject silently (`merge: rejected_shape`).
- `image_reader.py:29-31` catches bare `Exception` when constructing the LLM fixer and latches it off.
- Observed in the test run: a `RuntimeWarning` whose message contains Vietnamese text failed to render
  under a non-UTF8 console (`'charmap' codec can't encode character '\u1ea3'`) — diagnostics themselves
  can be lost on misconfigured consoles. **[verified in this session]**

### D11. Retry/latency budget
All individual retry loops are bounded (attempts caps: 12/8/6/6/5, Tesseract `timeout=60`,
`drawing.enhance` recursion guarded by size). But there is **no global time or work budget per image**:
worst case chains regions pass + full tile pass + 5 review passes + 3-engine ensemble per line +
hybrid per line + 2 LLM passes. Measured impact from project history: LLM diacritic made a 393-image
run 3.8× slower (memory record, 12/2026). CPU OCR is ~100× slower than GPU per project memory.
**[verified as design property; performance numbers from prior runs, not re-measured here]**

### D12. Memory / VRAM
- Up to **3 concurrent PaddleOCR instances** per worker process: main `readers[0]` + ensemble
  `mobile` + ensemble `server` (`ocr_router.py:90` + `ensemble.py:286-287`). Each holds det+rec models;
  on the 8 GB VRAM ceiling (project memory) plus `torch` (CPU build, preloaded for the
  libiomp5md.dll conflict — `paddle_engine.py:15-21`) plus VietOCR predictor
  (`hybrid_review.py:54-65`, lazily created, never released), peak usage is unmeasured in-repo.
  **[risk]** No `paddle`/`torch` memory release anywhere; models live for the whole batch process.
- `PaddleReader.read` writes every crop to a temp PNG on disk per call (`paddle_engine.py:54-57`) —
  per-line ensemble re-reads mean thousands of temp files per image; correct but I/O heavy. **[verified]**
- `pyvips` fallback for decompression bombs is bounded via tiled crops; ensemble crops are capped
  (`height 6..160`, `scale ≤ 6`, `width ≤ 1800`, `ensemble.py:237-247`). No unbounded image buffering
  found. `emf_text` caps at 8 MiB and 10 000 records (`emf_text.py:8,24`).

### D13. Hallucination / overcorrection surface
Eleven components can rewrite OCR text: ensemble merge, `_dictionary_fix`, `vietnamese_retry`,
`word_review`, `content_review`, `drawing` TERMS replacement, `phrase_review.complete`,
`text_correction._context_repair`, agents `spell`, `vlm_reader` corrections, `ocr_diacritic`.
Each has an individual gate (skeleton/digits/punctuation invariants, vote thresholds, `needs_review`
flags, before-text preservation), and the gates are the subsystem's real intellectual asset.
Residual risks: (a) gates are per-pass, not global — a chain of individually-accepted edits can drift
far from the pixels; only `first_pass_text` on the row records the origin; (b) `phrase_review.complete`
and `_context_repair` apply **without** any image evidence (text-only dictionary completion);
(c) VLM/diacritic paths are guarded, but the guard code itself is spread across 4 files.
Project history confirms real regressions occurred and were walked back (dictionary regressions,
CUÓN/CUỐN noise, no_marks loss) — the gating design is a response to observed hallucination.

### D14. Dead or near-dead code
- `GoogleReader` + `--ocr google|fallback` modes (`ocr_router.py:54-58,91`): requires
  `google-cloud-vision`, absent from every dependency file and from both venvs **[verified]**.
  Unreachable in practice; also `validate_arguments` blocks `--ocr-device gpu` for it.
- `pipeline/build/lib/**` — frozen stale copy (see §1), tracked in git.
- `enhance_region.sharpen` is a deliberate no-op stub (`enhance_region.py:25-31`) kept for API stability.
- `pipeline/silver_transfer/ocr.py` and `tesseract_engine.py` are `import *` shims to `core.ocr.*`
  (legacy package-layout compatibility).
- `hybrid_review` is dormant unless `SILVER_HYBRID_OCR=1` **and** vietocr+torch installed — both true
  in `.venv-gpu` **[verified]**, so it is actually active in GUI runs; but it is absent from the
  bundled runtime path and from dependency declarations.
- `core/ocr/__init__.py` empty — no re-exports, forcing deep imports everywhere.

### D15. Circular / cross-layer dependency smell
Not a true import cycle, but a tangle: `ocr_router` ↔ `paddle_engine`/`tesseract_engine` import
`Reading`/`TILE`/`overlaps` back from `ocr_router` (lines `paddle_engine.py:36,51`,
`tesseract_engine.py:44`); `drawing` imports `overlaps` from `ocr_router`; `ocr_diacritic` (AI) imports
`TERMS` from `ocr.drawing`; `ensemble` (OCR) imports from `processing.correction_rules`;
`region_merge` imports `processing.unicode_normalizer`. The `core.ocr` package has no defined boundary
with `core.processing` or `core.ai`.

### D16. Confidence semantics are inconsistent
Paddle returns per-box `rec_scores`; Tesseract confidence is averaged word→line
(`tesseract_engine.py:62-67`); ensemble confidence is mean-of-means (`ensemble.py:258-259`);
`TesseractReader.minimum=0.65` differs from the global 0.85; per-pass overrides via
`minimum=0` then manual threshold checks (`vietnamese_retry.py:34`, `word_review.py:106`).
Scores from different engines are compared in votes without calibration. No confidence calibration
or normalization exists anywhere. **[verified]**

### D17. Reading-order reconstruction is partial
`word_review.reading_order` only reorders adjacent same-baseline boxes and **bails out entirely for
>80 rows** (`word_review.py:119-120`); `pdf_reader` sorts by (y, x) globally (`pdf_reader.py:84-87`);
`regions.detect_blocks` sorts blocks by (top, left). There is no column/table layout model, so
multi-column documents and dense drawings get detection-order or crude-sort output. Classified:
**Partially implemented**.

## 5. Component reuse classification

| Component | Class | Rationale |
|---|---|---|
| `PaddleReader` (det/rec wrapper, model names, GPU probe, torch-preload DLL fix) | **WRAP** | Works; hide behind an engine adapter interface; keep the DLL workaround |
| `TesseractReader` + `find_tesseract` | **KEEP** | Clean, minimal, subprocess-bounded, tested indirectly; reuse as-is behind adapter |
| `emf_text.native_lines` | **KEEP** | Self-contained vector-text extraction, unrelated to recognition; unit-tested |
| `region_merge.merge_regions` | **REFACTOR** | Useful dedupe semantics; needs documented contract + consolidation with `overlaps()` dedupe (D4) |
| `regions.detect_blocks` (+`group_boxes`) | **WRAP** | Sound block discovery; expose as "layout provider" interface; tune constants via config |
| `deskew.rectify_line` | **KEEP** | Small, tested (`tests/test_ocr_deskew.py`), pure geometry |
| `enhance_region.enhance/text_scale` | **KEEP** (as policy object) | 48px-target policy is measured; make `sharpen` pluggable |
| `ensemble.merge_line` voting core | **REFACTOR** | Valuable, unit-tested algorithm; extract from module-level TERMS/_TIE_ORDER constants; separate "voting" from "dictionary fix" |
| `ensemble.TERMS` / `_dictionary_fix` | **REWRITE** (as config-driven corrector) | Hardcoded, regression-prone (D3, D7); replace with data-driven corrector shared with `text_correction` |
| `correction_rules` (`technical_match`, `distance`, `suggestions`) | **KEEP** | Pure, cached, reusable invariant/guard library — a natural seed for V2's guard layer |
| `correction_dictionary.json` | **KEEP** (extend) | Data asset; merge ensemble TERMS into it |
| review passes: `line_review`, `word_review`, `content_review`, `vietnamese_retry`, `retry_small`, `phrase_review` | **REFACTOR** | Good gates, duplicated mechanics (D2), scattered thresholds; consolidate into one "second-pass" framework with shared crop/resize/vote utilities |
| `drawing.py` | **INVESTIGATE** | Valuable for engineering drawings but coupled to private PaddleX API (D6) and hardcoded TERMS (D7); decide per-pass after checking paddleocr 3.7 public rec API |
| `hybrid_review` (VietOCR) | **INVESTIGATE** | Active in GUI runs but undeclared dependency; decide keep-vs-drop for V2 based on A/B value (no fresh evidence in repo) |
| `GoogleReader` | **REMOVE** (candidate) | Dormant, undeclared dependency; confirm no user relies on `--ocr google` before deleting (out of scope now) |
| `ocr_router.OCR.chunks` orchestration | **REWRITE** | God-method + env-var config (D5, D8); V2 needs an explicit pass-pipeline architecture |
| `ocr_diacritic` (gates: `fold`, `check_diacritic`, `check_fill`, edge/veto logic) | **KEEP** gates / **WRAP** driver | The safety gates are the crown jewels and well tested (`tests/test_llm_diacritic.py`); the Ollama driver can be wrapped |
| `vlm_reader` corrections path | **INVESTIGATE** | Overlaps with ocr_diacritic's role; two LLM correctors with different gates — consolidate in V2 |
| `agents.py` spell/inspect/read_region roles | **INVESTIGATE** | Third LLM correction path; assess overlap with ocr_diacritic before keeping |
| `image_reader.read` | **WRAP** | Keep as the conversion-system seam; move LLM hook behind the V2 interface, drop the global latch |
| `pdf_reader` OCR fallback (`_ocr_candidate`, `_merge_native`) | **KEEP** (boundary) | Well-gated fallback logic; V2 only needs to honor the same `pdf_page`/`pdf_image_retry` contract |
| `ocr_review.separate_image_ocr_details` / `export_clean_content` | **KEEP** | Export hygiene, orthogonal to recognition |
| `pipeline/build/lib/**` | **REMOVE** (candidate) | Stale tracked build artifact (D14); delete in a separate cleanup commit after V2 plan approval |
| `tools/test_ocr_folder.py` | **KEEP** (evolve) | Already a per-image harness with resume + per-image stats; extend into the baseline runner (§8) |
| `search_silver.py` SigLIP2 | **KEEP** (out of OCR scope) | Search-index prototype; not part of recognition; note `transformers` undeclared |

## 6. Dependency inventory

### Verified in this repo (read from source + executed commands)

| Dependency | Where declared | Installed (`.venv-gpu`, Python 3.12.14 x64) | Used by OCR |
|---|---|---|---|
| Python | README: 3.12 x64; `pyproject.toml`: `>=3.10` | 3.12.14 | all |
| paddleocr | `pipeline/pyproject.toml` extra `ocr-local` (`>=3.3,<4`) | **3.7.0** | `paddle_engine` |
| paddlepaddle-gpu | README install cmd (`3.2.2`, cu126); extra says `paddlepaddle>=3.2,<4` | **3.2.2 (GPU)** | `paddle_engine` |
| paddlex | transitive of paddleocr | 3.7.2 | via paddleocr |
| Pillow | `pyproject` (`>=10,<13`) | 10.2.0 | all image handling |
| numpy | `pyproject` (`>=1.26,<3`) | 2.3.5 | drawing/content_review/search |
| OpenCV (cv2) | transitive of paddleocr; **3 distributions installed**: opencv-python 5.1.0.95, opencv-python-headless 5.1.0.95, opencv-contrib-python 4.10.0.84 | (as left) | `drawing.py`, `content_review.py` import `cv2` directly but no package declares it **[verified gap]** |
| PyMuPDF | `pyproject` (`>=1.24,<2`) | 1.28.2 | `pdf_page`, `pdf_image_retry` |
| pyvips | extra `large-images` | 3.2.0 | decompression-bomb fallback |
| torch | **not declared anywhere** | 2.15.0+**cpu** | DLL-conflict preload (`paddle_engine.py:19`), hybrid VietOCR, search_silver |
| vietocr | **not declared anywhere** | installed | `hybrid_review` |
| Tesseract binary | external, auto-discovered | `C:\Program Files\Tesseract-OCR` expected; `vie`+`eng` traineddata required (README) | `tesseract_engine` |
| Ollama (local, `qwen3.5:4b` default) | external service, `127.0.0.1:11434`, redirects blocked (`ai_client.py:9-19`) | running per project memory | `ocr_diacritic`, `vlm_reader`, agents |
| google-cloud-vision | **not declared, not installed** | absent | `GoogleReader` (dead path) |
| transformers | **not declared, not installed** | absent | `search_silver` SigLIP2 (degraded) |
| PySide6-Essentials | `requirements.txt` (`>=6.7,<7`) | 6.12.1 in `.venv-ui` | app only |

Model checkpoints **[verified from source]**: `PP-OCRv5_server_det` (detection),
`latin_PP-OCRv5_mobile_rec` (default rec), `PP-OCRv5_server_rec` (ensemble), downloaded on first use
to `data/cache` / `PADDLE_PDX_CACHE_HOME`; Tesseract `vie`/`eng` traineddata; Ollama `qwen3.5:4b`
(9B evaluated and rejected per project memory); `google/siglip2-base-patch16-224` (search prototype only).

CUDA/GPU: optional. GPU requires `paddlepaddle-gpu` + CUDA-built build matching driver (README cites
cu126/paddle 3.2.2); `PaddleReader` probes and fails loudly without CUDA (`paddle_engine.py:22-34`).
Bundled runtime mode disables GPU/PaddleOCR entirely (Tesseract only).

### Conflict / gap notes
- `pip check` in `.venv-gpu`: "No broken requirements found" **[verified]** — but three OpenCV
  distributions coexist; import resolution order is fragile on upgrade. **[risk]**
- `torch` 2.15.0+cpu inside the *GPU* venv is intentional (DLL conflict workaround) but means GPU
  venv has no CUDA torch; anything in V2 needing CUDA torch must be planned explicitly.
- Undeclared-but-imported: `cv2` (direct imports), `torch`, `vietocr` — a clean install from
  `pyproject.toml` extras would produce a partially dead OCR subsystem.

## 7. Integration boundary (minimum contract for OCR V2)

The conversion system touches OCR at exactly four seams; V2 must satisfy these and nothing more:

1. **Construction** — replace `open_ocr(mode, minimum, device, tesseract_path, tesseract_languages,
   ensemble, regions, no_marks)` (`ocr_router.py:85`). Minimum V2 inputs:
   - `device: "cpu"|"gpu"` (from `--ocr-device`)
   - `min_confidence: float` (currently hardcoded 0.85 at `pipeline.py:799`, UI-defaulted elsewhere)
   - `tesseract: {path?, languages}` (optional)
   - feature flags → should become an explicit config object, not env vars (D8)
   - V2 additions to consider: engine selection, per-stage budgets (time/VRAM/LLM calls), review-policy level.

2. **Per-item calls** — three methods consumed today:
   - `ocr.image(path) -> list[Row]` (`image_reader.py:52`) — the only method the image path uses.
   - `ocr.pdf_page(page) -> list[Row]` and `ocr.pdf_image_retry(page) -> list[Row]`
     (`pdf_reader.py:65-67`, duck-typed via `getattr`) — PDF fallback.
   - `core/processing/archive_retry.py:72 retry(...)` re-uses the same object for ZIP partial retry.
   V2 may implement these as an adapter over a new internal API; signatures must stay compatible or
   the three call sites change.

3. **Row/output structure** — `{"page_number", "section_title", "content", "provenance": {...}}` with
   `provenance.stage="ocr"`, `bbox`, `coordinate_space`, `confidence`, `model`, plus the review/audit
   fields listed in §2.3. Downstream consumers that *require* specific fields:
   - `split_image_ocr_results.mjs` — filters on `provenance.stage in {ocr, emf_text}` and
     `detail` containing "No OCR text passed the confidence filter." (string coupling!)
   - `ocr_review.separate_image_ocr_details` / `text_correction._strip_debug_provenance` — keep only
     `stage`/`archive_member`/`member_extension` for delivery; everything else is diagnostics.
   - `vlm_reader.ocr_context` — reads `stage=="ocr"` chunks ≤160 chars.
   - `content_no_marks` (no_marks mode) is carried through `export_clean_content`.
   - V2 must preserve: stage tag, bbox+coordinate_space (for review UIs/debug), and the
     "no text passed filter" detail string *or* update the .mjs splitter in the same change.

4. **Status/error behavior** — on total OCR failure the reader must return
   `([], None, detail-with-"OCR failed: <Type>", "METADATA_ONLY", False)`
   (`image_reader.py:50-70`); partial success returns `"PARTIAL"`. `fill_silver` converts exceptions
   to `status="FAILED"` records; batch pause/resume is handled above OCR (PAUSED_EXIT_CODE).
   V2 errors must not escape as unhandled exceptions from `ocr.image` (the image path catches all,
   but PDF path propagates only via its own gates).

**Backward compatibility**: existing jobs' `checkpoint.json` validates settings equality on resume
(`pipeline.py:198-200`) — changing CLI flag names breaks resume of in-flight jobs only. The upload
format (`upload_ready`, `silver_content.jsonl`) must keep chunk shape `{chunk_no, page_number,
content, content_no_marks?}`.

**Progress/cancellation**: `SILVER_PROGRESS=1` JSON-lines protocol (`pipeline.py:40-42`,
`fill_silver.py:95-98`: `file_start`/`file_done`/`writing`/`record_written`) and pause-file polling
(`--pause-file`, checked per record in `fill_silver.py:114,195`). OCR itself has no intra-image
progress or cancellation — V2 should add a cancellation hook at pass boundaries (D11).

**Configuration requirements**: Tesseract path/languages, device, min-confidence, LLM model/limit/audit
path are persisted in `checkpoint.json` settings; V2 config must round-trip through the same mechanism
or resume validation must be relaxed.

## 8. Dependency & baseline evaluation

### Existing assets (all verified)
- **Unit tests**: 21 files in `tests/`, 136 tests, all passing in 2.9 s on `.venv-gpu`
  (`python -m unittest discover -s tests`) **[verified this session]**. OCR-relevant:
  `test_ensemble`, `test_regions`, `test_region_merge`, `test_enhance_region`, `test_ocr_deskew`,
  `test_line_review`, `test_word_review`, `test_hybrid_review`, `test_emf_text`,
  `test_ocr_no_marks`, `test_llm_diacritic`, `test_pdf_recovery` (mocks the OCR engine — useful
  contract template), plus review-agent tests. pytest is **not installed**; tests run via unittest.
- **Batch harness**: `tools/test_ocr_folder.py` — runs `open_ocr` over a folder, per-image stats
  (`rows/sua/co/errors/seconds`), resume via `per-image.jsonl`, summary.json, LLM stats. Proven on
  393-image runs (project memory).
- **A/B evidence base**: project memory records completed A/B verdicts (ensemble on/off, 4b vs 9b,
  denoise rejected, no_marks rejected, dictionary-regression fix) — these are the only measured
  comparisons that exist; none are stored as reproducible scripts in-repo beyond the folder tool.
- **No benchmark datasets, no ground-truth transcriptions, no CER/WER scripts, no RAM/VRAM
  measurement tooling** exist in the repo. **[verified absence]**

### Recommended baseline plan (no fabrication; to be executed after approval)
1. **Freeze a golden set**: pick 30–60 images from the existing `server test` corpus (already used by
   prior A/B) + a handful of scanned PDF pages; hand-transcribe ground truth (text + line boxes for a
   subset). Store under a git-ignored `benchmarks/` with a manifest (image hash, source, annotator,
   date). This is the only new data work required.
2. **Metrics**:
   - Detection: line-level recall/precision via IoU ≥ 0.5 against annotated boxes (subset only).
   - Text: CER and WER (Vietnamese-aware: report both with and without diacritic folding, since
     several gates are mark-sensitive) using `jiwer` or a 30-line script; compute on ensemble-output
     rows matched to GT lines.
   - Latency: per-image wall time — already produced by `test_ocr_folder.py` (`seconds` per image);
     extend to per-pass timers inside a V2-instrumented run.
   - Memory: peak RSS via `tracemalloc`/`psutil` per image; peak VRAM via
     `paddle.device.cuda.max_memory_allocated` + `nvidia-smi` sampling for the 3-instance ensemble
     configuration (D12).
   - Failure rate: exceptions per image (tool already counts `errors`), plus silent-degradation count
     (warnings emitted per run — currently invisible; add a counter).
3. **Runner**: extend `tools/test_ocr_folder.py` into `tools/bench_ocr.py` with
   `--config <yaml>` (engine set, passes on/off, device), writing `rows.jsonl` + `metrics.json`;
   identical corpus + config for both legs (one-variable A/B rule from project memory).
4. **Baseline legs to record before V2 work**: (a) current default GUI config (regions+ensemble+
   no_marks+hybrid), (b) tiles-only legacy path (`--no-regions --no-ensemble`), (c) paddle-only no
   Tesseract, (d) +LLM diacritic. Store summary.json + metrics per leg; do not merge legs.
5. **Regression gate**: keep the 136 unittest tests green as a hard gate for any V2 change that
   touches shared modules; add contract tests replicating `test_pdf_recovery.py`'s mock-engine style
   for the V2 adapter (§7).

## 9. Recommended OCR V2 migration strategy

1. **Freeze first** (this commit already is the checkpoint). Record baseline legs (§8.4) before any
   V2 code lands, so "better" is measurable against the exact legacy default config.
2. **Build the seam, not a fork**: implement V2 behind an adapter that presents exactly the §7
   contract (`image/pdf_page/pdf_image_retry` + row schema). Wire it as a new `--ocr-engine v2` style
   option beside the existing path; default remains legacy until A/B sign-off. No existing module is
   modified during V2 development except the constructor seam.
3. **Port the assets, not the structure**:
   - Keep: `correction_rules` guards, `ocr_diacritic` gates, `deskew`, `emf_text`, `region_merge`
     semantics, `regions` block discovery, Tesseract/Paddle readers (wrapped).
   - Rebuild as a declarative pass pipeline: each review pass becomes a registered stage with
     explicit inputs (rows, image, engine pool), a budget, and an audit record — replacing the
     `chunks()` god-method and env-var toggles.
   - Unify the crop→resize→vote mechanics (D2) into one shared utility and the skeleton normalizer
     (D1) into one function in a new `core/ocr/textutil` (or V2 equivalent).
   - Merge the three term lists (`ensemble.TERMS`, `correction_dictionary.json`, drawing TERMS) into
     one data file loaded by the corrector stage.
4. **Budget everything**: per-image wall-clock cap, per-pass attempt caps (already present), a
   VRAM-aware engine pool (share one PaddleOCR det instance; load rec models on demand; release
   between batches) — directly addresses D11/D12.
5. **Observability**: every pass writes `{stage, decided, evidence, latency_ms}` into provenance;
   silent `warnings.warn` degradations become counted, reportable events (D10).
6. **Cleanup sequence after V2 parity**: remove `pipeline/build/lib` (tracked artifact), delete
   `GoogleReader` + `--ocr google` mode, declare or drop `vietocr`/`torch`/`cv2` in pyproject — each
   as a separate commit, only after V2 replaces their function.
7. **Do not touch**: non-OCR converters, export formats, chunking, app pages other than the OCR
   option widgets, `text_correction` font/mojibake logic (OCR-stage hooks only).

## 10. Unresolved technical questions

1. **PaddleX private API** (`paddlex_pipeline._pipeline.text_rec_model`): does paddleocr 3.7 expose a
   public recognition-only API? If yes, `drawing.py`/`content_review.py` can be re-targeted; if no,
   decide whether to pin paddleocr or drop those two passes. (Needs a runtime probe — out of
   analysis-only scope.)
2. **Hybrid VietOCR value**: it is active in GUI runs but never A/B'd against ensemble-only in the
   repo. Is it worth declaring as a dependency in V2, or fold its role into the ensemble?
3. **Two LLM correctors** (`ocr_diacritic` in-process vs `vlm_reader` corrections vs agents `spell`):
   which single path should own LLM-based text repair in V2? Overlap is real but unmeasured.
4. **Reading order for >80-row images**: current code gives up (`word_review.py:119`). Does the
   corpus contain multi-column layouts that need a real layout model, or is adjacent-sort enough?
   Needs corpus inspection.
5. **Bundled-runtime OCR**: bundled mode is Tesseract-only and skips PaddleOCR entirely — is that
   still a product requirement for V2, or can V2 ship models with the bundle?
6. **`content_no_marks`**: the app enables `SILVER_OCR_NO_MARKS=1` by default, but project memory
   records a negative verdict for the old no-marks experiment. Confirm the current additive
   `content_no_marks` field is the intended behavior and whether downstream search uses it.
7. **VRAM budget**: no measurement exists for the 3-PaddleOCR-instance ensemble on the 8 GB card;
   V2 engine-pool design needs this number (baseline step §8.4).
8. **`--ocr-min-confidence` 0.85 is hardcoded** in the job-runner path (`pipeline.py:799`) while the
   CLI exposes it; should V2 expose it in the UI, or is 0.85 a settled product decision?
9. **Golden-set licensing/privacy**: the `server test` corpus contains client project documents;
   confirm storage/handling rules before committing annotations (even hashed manifests).

---

### Audit method note
All findings were produced by reading source in this repository, running the existing unittest suite
(136 passed), querying installed package versions in `.venv-gpu`/`.venv-ui`, and `pip check`. No OCR
was executed against images during this audit; performance and accuracy claims are limited to what
the source, tests, and prior project records state. One display artifact was encountered and resolved:
the tool harness redacts strings matching `TOKEN = re.compile(...)` as `[REDACTED:password]`; the
actual file bytes were verified via byte-level inspection (e.g. `phrase_review.py:22`,
`text_correction.py:473`) and are syntactically valid.