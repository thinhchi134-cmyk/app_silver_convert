# Phase 03 preflight — 18 December 2026

Status: **Primary Detection Completed — Secondary Detectors Pending** (user authorized).
Historical independent regression: 446/446. Preflight regression recorded below.

Confirmed fixes:

- Candidate boundary flags now use the polygon and input buffer, with the existing
  1px geometric tolerance. Tile/image perimeter is a separate dictionary. Padding
  intersection and potential content-edge clipping are distinct hypotheses.
  Logo bbox [138,80,170,90] in 186x126 now has all candidate contact flags false.
- Failed inference spends call/tile budgets before launch. Empty scale filters
  return structured failure; default adapter registration is lazy and guarded.
  Errors raised while consuming Paddle's prediction generator are translated.
- Cache includes actual RGB uint8 tile bytes, shape, preprocessing/resampling,
  geometry, image/frame, effective adapter configuration and resolved device.
  Model directory now participates in configuration identity. Paddle hashes all
  local checkpoint filenames and bytes at initialization, and receives the checked
  directory explicitly. Unknown checkpoint hashes use an adapter-session namespace;
  they cannot reuse another adapter's cache. Historical null hashes stay null.
- Tile memo includes padding fill and returns read-only arrays. The provider owns
  one immutable normalized image; geometry-only keys are local to that provider.
- Transform translation now uses actual integer raster crop origin, including
  fractional-scale tiles. Processing boxes retain their fractional offset inside
  that raster window. Tile inverse returns normalized coordinates; inverse EXIF
  returns source coordinates without rounding. Existing EXIF tests cover all eight
  orientations against integer mapper pixel centers.
- Paddle import precedes automatic device probing (torch preload inside the import
  helper); closing an adapter resets its initialized identity.

Evidence: `data/benchmarks/phase03-preflight/` contains 80 derived artifacts and
816 preserved candidates. Only boundary metadata was corrected; original artifacts
remain unchanged, linked by SHA256. All historical candidates had integer tile
origins within 1e-8, so no detection rerun or polygon change was required. These
artifacts do not retroactively assert the historical checkpoint hash. The migration
rejects old padded artifacts without an original plan rather than guessing padding.

No recognition, new dependency, model download, legacy modification or production
activation. Secondary CRAFT/DBNet++ remain pending. Tests and tools are the only
code touchpoints outside `core/aero/`. Unrelated Phase 00B harness files are excluded
from the checkpoint, as are data, logs and model weights.
`nRegression: **456 tests passed in 18.951s**, including real Paddle CPU/GPU integration. Log: `tmp/phase03-preflight-tests.log` (gitignored).
