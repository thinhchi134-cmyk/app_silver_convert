# Phase 05 · Text Region Reconstruction

Implemented for human review. Phase 06 has not started. See [Phase 04 preflight](PHASE04_REPORT.md#phase-05-preflight).
The approved checkpoint is 1f2c181. Phase 03 remains Primary Detection Completed — Secondary Detectors Pending.

## Implementation and review policy

- core/aero/reconstruction.py implements ReconstructionConfig, ReconstructionNode,
  ReconstructionEdge, ReconstructionHypothesis, ReconstructionDecision,
  ReconstructedRegion, ReconstructionResult and ReconstructionExecutionReport.
  Each result embeds the unchanged arbitration snapshot. Follow occurrence refs
  into originals for polygons, tile, pass, scale and detector, group IDs into
  arbitration groups and decisions for alternatives, and pair IDs into measurements.
  Upstream unresolved regions and unprocessed tile evidence remain intact.
- core/aero/controller.py adds explicit detect_and_reconstruct. tools/aero_reconstruct.py
  supports replay, detect, controlled and benchmark with exclusive output creation.
  Only detect launches inference. tests/test_aero_reconstruction.py adds 15 tests.
- STRtree indexes representative polygons per source SHA256 and frame. Other
  observations remain accessible through membership. Pairwise assemblies are capped
  at two fragments by design. All members must agree on orientation, transverse
  alignment, height, overlap, gap and a facing internal tile edge. Multiple eligible
  partners or outside conflicts retain alternatives. No graph component is merged.
  Containment offers granularity alternatives. A parent with separated children
  can suggest the first separated pair as a split while preserving the parent.
- Multipart regions preserve individual polygons. Crop envelopes bound the parts
  or extend a single crop without changing evidence. No hull fills empty space.
  Source perimeter and padding block recovery. With verified file hash and frame,
  inverse EXIF maps normalized tile sides to raw image axes. A narrow grayscale
  strip spans the edge. OpenCV Otsu minority polarity, contrast and projection
  occupancy test local support. Empty gaps and full transverse strokes defer
  assembly. These local signals can also come from drawing geometry.
- Defaults are uncalibrated synthetic choices. Axis aspect 1.2, angle 6 degrees,
  transverse offset 0.25 height, relative height 0.8, gap 0.5 height, projected
  overlap 0.3 and containment IoS 0.98 are configurable. Contrast floor 24 and
  projection bounds 0.12–0.88 were exercised on both polarities. A probe includes
  up to two pixels inside the edge. Region extension is capped at 12 pixels.
  No threshold was fitted to benchmark counts.
- Hard defaults cover 10,000 observations, 5,000 nodes, 20,000 edges, 40,000
  relationships, 64 hypotheses per reference, 256 vertices per polygon, 200,000
  geometry calls, 500 local probes and four million analyzed pixels. Exhaustion
  flags partial results and retains unprocessed evidence. Five seconds is advisory.
  Analysis limits exclude full-frame decoding, snapshot copying and file hashing.
  Missing, mismatched or ambiguous identity uses geometry only with explicit status.

## Reproduction

Run with the existing .venv-gpu Python and fresh output paths.

    python tools/aero_reconstruct.py replay INPUT.json --out NEW.json
    python tools/aero_reconstruct.py replay INPUT.json --source IMAGE --out NEW.json
    python tools/aero_reconstruct.py benchmark data/benchmarks/phase04-sanity20 --out NEW_DIR
    python tools/aero_reconstruct.py controlled --out NEW_CONTROLLED_DIR
    python tools/aero_reconstruct.py detect IMAGE --out NEW.json

Use --config for a JSON object of overrides. Final results use
data/benchmarks/phase05-sanity20-v2 and phase05-controlled-v2. Earlier exploratory
runs are retained separately. Each mode had 15 verified rasters and five EMF
entries outside scope. No limits exhausted. Both passes preserved all 816 original
observations each and matched 447 hypotheses to 447 decisions each across 80 files.

|Mode|Input|Nodes / representatives|Edges|Fragment attempts|Boundary|Granularity|Split|Geometry calls|Upstream unresolved|Pending refs|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Context|100|100|54|54|3|0|0|870|50|64|
|Native|172|107|56|51|4|5|0|922|75|64|
|Combined|272|163|159|119|6|40|0|1773|207|134|
|Multiscale|272|163|159|119|6|40|0|1773|207|134|

Pending refs count representatives involved in any nonaccepted proposal, including
rejections. Upstream counts refer to occurrences. They cannot measure resolution rate.

|Mode|Accepted geometry / pixel|Alternatives|Rejected|Deferred geometry / pixel|Probes / pixels|Total ms geometry / pixel|Sampled RSS MB geometry / pixel|
|---|---:|---:|---:|---:|---:|---:|---:|
|Context|0 / 0|0|57|0 / 0|0 / 0|31 / 483|72 / 134|
|Native|0 / 1|5|53|2 / 1|2 / 13692|58 / 482|74 / 136|
|Combined|0 / 1|40|123|2 / 1|2 / 13692|100 / 587|72 / 134|
|Multiscale|0 / 1|40|123|2 / 1|2 / 13692|115 / 566|74 / 136|

Totals cover 20 entries per mode including verification and decoding when requested,
excluding JSON I/O. RSS is the largest end-of-stage process sample. The regression
run overlapped benchmarking. Timings are descriptive only.

## Examples and limitations

Combined Brotex retained 11 representatives and accepted one bounded crop extension
with contrast 174 and minority occupancy 0.155 across 13,174 pixels. The same
observation accounts for native and multiscale acceptance. This does not confirm text.
The map retained 58 representatives and 23 granularity alternatives. Each logo
retained three representatives and rejected two assembly attempts.
wp_20140809_027 retained 123 upstream unresolved occurrences among 130. Its 64
representatives generated 100 edges, 85 rejected fragment attempts and 15 granularity
alternatives. Two perimeter proposals were rejected and the internal strip had
blank projections at 0.039 occupancy, so recovery stayed deferred.

No real fragment assembly was accepted. Controlled images yielded eight decisions
from eight hypotheses. Both continuous polarities accepted multipart assembly and
retained extension as an alternative. Blank and crossing-line cases deferred both
operations. Four local overlays show blue observations and orange accepted envelopes.
Rotation is tested geometrically. Pixel gap probes use dominant-axis rectangles,
so oblique and low-contrast cases remain limited. Alternative group members are
available for review but are not separately expanded. No ground-truth accuracy
or text completeness assessment is available.

## Acceptance and readiness

- [x] 1–5. Preflight, provenance, controlled assembly, clipping and granularity tested.
- [x] 6–10. Competing chains, layout, missing sources, evidence and alternatives tested.
- [x] 11–13. Partial budgets, isolated offline subprocess and both benchmarks verified.
- [x] 14–15. Full unittest discovery passed 491 tests in 22.776 seconds (tmp/phase05.log).
  Production, GUI, export and legacy OCR remain unchanged.

Review the Brotex extension and controlled examples before authorizing Phase 06.
No recognition, model installation or secondary inference was performed by reconstruction.
