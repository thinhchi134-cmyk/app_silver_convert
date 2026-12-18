# AERO Phase 04 review · 18 December 2026

Implemented and verified. Awaiting human review before Phase 05.
Phase 03 checkpoint ec0ef80 has status **Primary Detection Completed — Secondary Detectors Pending**.
See [preflight](PHASE03_PREFLIGHT.md) for boundary, checkpoint identity,
pixel hashing, budget, registry, scale filtering and coordinate fixes. The old
checkpoint identity remains unknown. Derived metadata was replayed without inference.

## Implementation

- core/aero/arbitration.py defines ArbitrationConfig, PolygonRelation,
  CandidatePairEvidence, ArbitrationDecision, CandidateGroup, ArbitrationResult,
  ArbitrationExecutionReport, ConfidenceCalibrator and the offline candidate reader.
- core/aero/arbitration_geometry.py validates source polygons, indexes them and
  measures and classifies relationships.
- core/aero/arbitrate_stage.py preserves originals, builds complete-link groups,
  records decisions and unresolved regions, and consumes Phase 03 residual evidence.
- core/aero/controller.py exposes detect_and_arbitrate for explicit use.
- tools/aero_arbitrate.py supports replay, benchmark and detect. Output files use
  exclusive creation. The benchmark requires a new directory.
- tests/test_aero_arbitration.py adds 20 unittest cases. Documentation includes
  this report, PROGRESS.md, DECISION_LOG.md and the preflight note.

Run from the repository root with the existing GPU environment's Python.

    python tools/aero_arbitrate.py replay <detection.json> --out <new.json>
    python tools/aero_arbitrate.py benchmark data/benchmarks/phase03-preflight --out <new-directory>
    python tools/aero_arbitrate.py detect <image> --out <new.json>

Use --config with a JSON object of ArbitrationConfig overrides. Only detect
invokes a detector. Replay accepts Phase 03 per-entry or wrapped CLI JSON.

## Policy and limitations

Installed versions inspected were Shapely 2.2.0, NumPy 2.3.5, SciPy 1.18.1
and Pyclipper 1.4.0. The first two perform geometry. STRtree queries use expanded
bounds per image and frame. Only nearby pairs receive polygon operations.
Dense overlap can still produce quadratic hits. Intersection and union areas,
IoU, IoS, directional containment, area and side ratios, centroid distance,
major-axis angle, projected overlaps, gap and transverse alignment use source
coordinates. Invalid geometry stays in evidence without repair or representative.
Bounding boxes only accelerate pair selection. No polygon is reconstructed.

All values below are configurable synthetic policy v1 defaults, uncalibrated.
They encode deliberately conservative examples tested on known rectangles and
rotations. No labeled data was used to optimize them.

- Topologically equal polygons qualify as exact duplicates. Near duplicates need
  IoU and smaller/larger area ratio at least 0.90, axis difference at most 5 degrees,
  transverse center displacement at most 0.25 shorter height, and no padding or
  clipping concern. Aspect below 1.2 leaves the axis undefined.
- IoS at least 0.98 indicates containment. Area ratio below 0.65 then flags a
  possible granularity conflict. Both defer. Proximity is 0.5 shorter height
  for fragment gaps. A fragment hypothesis also needs different tiles, clipping,
  aligned axes and height ratio at least 0.90. Other overlaps stay partial or
  ambiguous. Disjoint neighbors without fragment evidence remain independent.
- A group requires a duplicate edge between every pair. Stable ID order breaks
  competing clique choices. Cross-group duplicate edges remain explicit conflicts.
  Prefer an observation without clipping, then without padding intersection,
  then native scale, then stable occurrence reference. Scores remain in the pool.
  ConfidenceCalibrator is an interface only. No score influences selection.
- Each decision links original IDs, scoped occurrence refs, detector/pass/tile/scale,
  config hash, original evidence and incident pair IDs. Pair records contain
  measurements and classifications. Group IDs are scoped to one arbitration result.
  A representative is a reference for downstream review. Uncertainty can coexist
  with a representative. Unprocessed tiles retain tile IDs when no plan is available.
  Deferred requests refer to unresolved region indices. None ran.
- Hard limits per invocation are 10,000 candidates for geometry, 100,000 pairs,
  300,000 counted geometry calls, 256 vertices per polygon and 64 members per group.
  Operations count geometry construction, validation, area, bounds, centroid,
  oriented rectangle and pair overlays/equality. Spatial hits are counted separately.
  Exhaustion returns partial and conservatively flags all observations for review.
  Evidence storage still scales with input size. Five seconds is advisory.

## Sanity-20 offline results

Artifacts are under data/benchmarks/phase04-sanity20/ with report.json and
80 per-entry files. Each mode had 15 successful raster inputs and 5 EMF cases
outside scope. All modes had zero invalid geometries, exhausted budgets,
ambiguous pairs and complementary pairs. Precision, recall and F1 remain null.

|Mode|Inputs|Representatives|Duplicate groups|Members in duplicate groups|Unresolved|Pairs / possible|Geometry calls|
|---|---:|---:|---:|---:|---:|---:|---:|
|Context|100|100|0|0|50|54 / 1540|870|
|Native|172|107|65|130|75|232 / 4963|2192|
|Context + native|272|163|82|191|207|614 / 12084|4702|
|Multiscale|272|163|82|191|207|614 / 12084|4702|

|Mode|Exact|Near|Containment|Partial overlap|Granularity|Independent|Conflict edges|Median ms|Total ms|Largest sampled RSS MB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Context|0|0|0|34|0|20|34|0.77|40.58|54.71|
|Native|32|33|5|76|0|86|81|1.53|73.71|55.34|
|Context + native|47|91|60|235|8|173|305|2.68|141.65|54.31|
|Multiscale|47|91|60|235|8|173|305|2.52|139.74|55.13|

Latency covers the arbitration stage on raster entries, excluding file I/O,
JSON serialization and model inference. RSS is a process snapshot after the stage.
It includes the runtime and other live allocations. No peak measurement was taken.
Pair counts are observations across pairs, so they can exceed group counts.
The combined mode has 81 singletons and 82 duplicate groups. Singletons may
still overlap other groups. Two duplicate edges cross group boundaries and
remain conflicts. No candidate reduction establishes an accuracy improvement.

|Combined-mode example|Input|Representatives|Duplicate groups|Unresolved|Real decision evidence|
|---|---:|---:|---:|---:|---|
|brotex.jpg|11|11|0|3|p0 native/context IoU 0.33556, granularity conflict retained|
|ban do hien trang.jpg|84|58|22|61|p3 native/context IoU 0.96722, near duplicate. p11 IoU 0.59889, granularity conflict|
|wp_20140809_027.jpg|130|64|43|123|p5 context/native IoU 0.92626, near duplicate. 206 partial overlap pairs|
|logo-cotec.jpg, each of two entries|6|3|3|6|p0 exact context/native match. Eight partial overlap pairs remain|

## Verification and acceptance

The complete unittest suite passed 476 tests in 23.646 seconds. Preflight passed
456 tests in 18.951 seconds after the independently reported 446-test baseline.
Logs are in tmp/phase04-regression.log and tmp/phase03-preflight-tests.log.
Real Paddle integration ran only as part of regression. Cross-detector evidence
is synthetic. The live controller path was tested with a fake detector.
A separate artifact comparison verified original SHA256 links, candidate equality
after reversing the boundary correction, and exactly one membership per occurrence
for 816/816 observations across 80 files.

- [x] 1–3. Preflight documented, geometry checked against analytical examples,
  spatial indexing checked against exhaustive intersections, cross-tile and scale covered.
- [x] 4–6. Mock secondary identities, ambiguous and complementary preservation,
  and the non-transitive chain verified across all permutations.
- [x] 7–9. Provenance and conservation verified, hard limits exercised,
  offline replay tested in a fresh process without Paddle or legacy OCR imports.
- [x] 10–12. Four-mode replay completed, regression passed, legacy isolation retained.

Phase 05 can consume these groups after review. The high unresolved count on
dense images warrants review of containment and line boundaries. Ground truth
is still needed for calibration. No secondary model, recognition, reconstruction,
GUI, export or production changes were introduced.

## Phase 05 preflight

Phase 04 approved by user. Across 80 artifacts and 816 observations, every
duplicate group passed all-pairs verification and representative plus alternatives
covered each member. Cross-group conflicts, decisions and incident pairs remain
available. 207/272 combined and 123/130 on wp_20140809_027 count unique occurrence
references, including propagated group uncertainty. On that photo 115 carry partial
overlap, 42 containment, six inconsistent grouping and one boundary signal.
Reasons overlap. These counts do not measure errors. No pair met the joint
different-tile, clipping, axis, gap and height gates for complementarity.
Keep thresholds unchanged and use controlled fixtures. Source polygons are in
pre-EXIF coordinates. SHA256 and frame permit external lookup, but artifacts
alone lack pixels, dimensions and explicit EXIF orientation for mapping tile sides.
Use verified raw frames and derive side directions from EXIF when available.
Preflight regression passed all 476 tests in 51.810s (tmp/pre05.log).
