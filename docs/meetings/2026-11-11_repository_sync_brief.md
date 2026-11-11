# Repository synchronization and Lucey meeting brief

Prepared 2026-11-11. The email says “tomorrow (Nov. 11)”; confirm the calendar date of the 9:30 meeting. This is a read-only research review plus meeting notes, not a new extraction or calibration run.

## Opening statement

“Our repository handles the orbital side: reading M³ binary products, retaining metadata and precision, and checking extracted values. ATLAS handles the laboratory side: linking RELAB spectra to Apollo chemistry and maturity, synthesizing M³ bands, and evaluating prediction models. We now need a shared, versioned table connecting those workflows. My proposed first joint result is a Lucey-plane plot with carefully matched Apollo measurements and separately identified actual M³ pixels.”

Do not claim that extraction agreement validates FeO or that an orbital pixel is the same physical material as an Apollo laboratory specimen.

## Versions inspected

- Local m3-regolith: main, `7f078c5ca21ee6647105bb5e590f5b0344fb1a25`.
- GitHub m3-regolith main: `f82e97dfc8a18c0420ef5dc5ad9888412102413c`. One README-only commit ahead of this checkout. No pull or history changes performed.
- ATLAS main: `b1d6f395339595af23064746ac6c86f3a5c1ad16`.
- Existing untracked material includes the separate GDAL validation directory and meeting notes. Being present locally does not mean it is published on GitHub.

Evidence levels: current code and files inspected; existing numerical reports inspected but their extraction runs not repeated; upstream dataset/model claims identified from pinned manifests and documentation, not independently remeasured or retrained. The complete local pytest suite was rerun successfully during this review.

## Walk through our repository in this order

1. **GitHub README:** research purpose, validation results and limitations. Its newer text distinguishes the original-reader comparison from the advisor's full export/backend comparison.
2. **`src/lunar_m3/data_loading/pds3_envi.py`:** `read_envi_header` (line 26), `read_envi_image` (110), `_envi_dtype` (143). This is the actual binary reader, not a screenshot export.
3. **`src/lunar_m3/data_loading/m3_loader.py`:** `M3Cube`, `get_pixel_spectrum`, `pixel_validity`, and `load_m3_cube` (62). These expose spectra and retain quality metadata.
4. **`src/lunar_m3/stage1.py`:** `validate_vrt` (67), `ProductSet` (105), `export` (194), CLI (257). This joins the three products into a reproducible extraction interface.
5. **Evidence:** `results/extractor_comparison/`, `docs/validation/2026-10-12_stage1/`, and the local `results/gdal_validation/`. Show their summaries and one overlaid-spectrum figure, then explain what each comparison tested.
6. **Scientific extensions:** `src/lunar_m3/feo.py`, `configs/original_calibration.json`, and the preprocessing/features/models modules. These are provisional analysis tools, not validated chemistry. The present FeO constants are not the original Lucey 1995 equation.

Some older architecture/methodology/roadmap documents describe earlier scaffolding and preprocessing defaults. Use executable code and current evidence when explaining behavior.

## Explain extraction in plain language

The IMG file is a sequence of numbers. The HDR tells us how to interpret them: dimensions, numeric precision, byte order, band arrangement, wavelength units, missing-data value and bad bands.

For `M3G20090107T011405`, the recorded layout is 11,935 lines × 304 samples, with 85 reflectance bands. RFL and OBS use Float32; LOC uses Float64. The sources are little-endian and band-interleaved-by-line (BIL).

The current reader checks the expected byte count and opens the original image read-only using a memory map. BIL storage is viewed as `(line, band, sample)` and exposed as `(line, sample, band)`. This rearranges array axes, not the lunar image orientation: no rotation, resampling, smoothing or reflectance normalization occurs in decoding.

Python arrays are zero-based. `get_pixel_spectrum(x,y)` reads `data[y,x,:]`. Stage-1 plane numbers are one-based and converted internally with `band-1`. State both conventions whenever exchanging coordinates.

Wavelength units must be supplied explicitly by the header or an explicit override. The loader represents wavelengths in micrometres. Header/VRT agreement is a metadata check; it is not independent pixel-value verification. The VRT check also verifies a complete source mapping without resampling.

The quality mask combines finite values, the source NoData sentinel and bad-band flags. For this snapshot, the first two reflectance bands are invalid. A numeric sentinel such as -999 is not a reflectance measurement. Invalid channels remain identifiable rather than being filled or interpreted as chemistry.

Stage 1 can export 85 RFL + 3 LOC + 10 OBS + 1 derived elevation plane = **99 data tables**, with dictionary and manifest. Elevation is radius minus 1,737,400 metres, using Float64 and preserving invalid values. It is height relative to that spherical reference, not an independently validated terrain model. The current exporter supports chunks and optional regions, so it need not load the full cube into memory.

## What the validation actually establishes

| Evidence inspected | Recorded result | Scope and caveat |
|---|---|---|
| Frozen original reader versus unchanged advisor reader | 11 coordinates: 935 RFL, 110 OBS and 85 wavelengths exactly equal | Both pixel readers use NumPy memmap; cross-implementation evidence, not independent decoding technology |
| Original-reader LOC comparison | Maximum radius discrepancy about 0.0598 m | Historical reader cast Float64 to Float32; current code preserves source precision |
| Local direct GDAL ENVI versus frozen original | 111 coordinates × 85 bands: 9,435 raw pairs; zero RFL mismatches; max error/MAE/RMSE zero | 9,213 valid pairs, 222 invalid pairs; invalid matches are not physical reflectance validation. This evidence directory is currently untracked |
| Same GDAL comparison, ancillary values | 1,110 OBS exact; legacy LOC equals GDAL after Float32 casting | LOC radius discrepancy up to 0.0615 m is consistent with the historical precision loss |
| Committed advisor GDAL-array versus memmap export report | 99/99 data-table hashes identical | Full output equality between backends is recorded; hashes were not recalculated during this meeting review |
| Committed independent byte-offset checks | 2,310/2,310 passed: 840 RFL, 315 LOC, 1,050 OBS, 105 elevation | Five boundary plus 100 seeded random coordinates; eight selected RFL bands; TSV comparisons use tolerance. Bands 1–2 check expected bad-band masking |
| Current unit/regression suite | 62 tests passed | Software regression evidence, not 62 independent lunar measurements |

Both full-export directories are present: `results/stage1_memmap/` and `results/stage1_gdal/`, each containing 99 data TSVs plus a dictionary TSV and manifest. All seven required input files are now colocated under `data/m3_stage1_inputs/`. Their presence was checked; their large contents were not rehashed today. The older local GDAL summary describes an earlier split-directory state and should remain historical evidence, not be silently rewritten.

The direct source-check script writes to its historical report path. Do not rerun it unchanged if preservation of that evidence is required; a future rerun needs a new output destination.

Still open: numerical NASAView comparison; V01 RFL label references to V03 ancillary products versus the selected V02 LOC/OBS; independent geographic alignment; reflectance calibration; orbital-to-laboratory transfer; FeO accuracy. Equal dimensions do not prove equal geolocation.

## How ATLAS complements us

All paths below are within `M3_RELAB_Atlas_Crosswalk_v1/` at the inspected ATLAS commit.

| Topic | m3-regolith | ATLAS |
|---|---|---|
| Primary input | Actual orbital RFL/LOC/OBS binaries | Laboratory spectra, sample identities, chemistry and maturity sources |
| Main strength | Decoding, masks, precision, extraction evidence | Crosswalks, source claims, synthetic M³ bands, model comparisons |
| Spectral representation | Native 85-channel orbital measurements | RELAB spectra integrated through M³ band responses |
| Chemistry | Provisional estimates; no newly established assays | Direct and parent-associated FeO labels with differing evidence strength |
| Validation | Reader/backend/source-value checks | Grouped laboratory prediction evaluation and domain diagnostics |
| Shared work | Wavelengths, band indices, quality flags, Lucey observables and provenance | Same interface must preserve specimen scope and measurement provenance |

Current upstream inventory is substantially newer than our October 27 discussion:

- `data/source_extracts/README.md` reports a 214-sample chemistry index, 174 samples with FeO and 157 with maturity. These source counts are not counts of matched spectra.
- `data/relab_m3_v1/relab_m3_manifest.json` describes 1,437 laboratory measurements mapped to 85 synthetic M³ bands. These are **not actual orbital pixels**. It records band-response weighting, PCHIP interpolation, coverage requirements and source hashes.
- `data/ml_combined_v2/m3_feo_isfeo_ground_truth_v2_manifest.json` reports 524 spectra / 108 Apollo parents, 523 FeO-labelled spectra / 107 parents, and 113 maturity-labelled spectra / 29 parents. Multiple spectra from one parent are correlated observations.
- The direct-chemistry subset contains 105 spectra / 33 parents. This is a better starting point for manual specimen review than treating all parent-linked labels as equally strong, but “direct” still needs source/fraction verification.
- Combined targets average accepted claims, including parent-level associations. Ask whether that aggregation is appropriate for each material. Do not average contradictory fractions or methods merely to obtain a single label.
- `m3_feo_ml_v3/README.md` describes grouped model evaluation, saved estimators, interpretability and orbital screening. Upstream explicitly cautions against declaring any model an established orbital calibration. These models were not retrained or externally validated in this review.

The old “about 56 matches” and “11 candidates” should not be presented as the current inventory. Nor should the new 523 labelled spectra be presented as 523 independent measured compositions.

## Integration decisions that matter scientifically

1. **Band compatibility:** upstream application expects bands 1–74; our source has bad bands 1–2. Finite -999 values can reach model prediction in `m3_feo_ml_v3/apply_feo_models_to_m3_v3.py` even though physical-range flags identify the problem. Do not interpret those predictions as valid. Agree on a supported band set and matched training before deployment; do not fill missing channels with zero or reorder columns silently.
2. **Which Lucey equation?** The supplied 1995 figure uses origin `(0.01,1.26)` and predicts elemental Fe: `theta = -atan((R950/R750-1.26)/(R750-0.01))`, radians; `Fe wt% = 17.83*theta-6.82`. Our provisional configuration uses different constants and FeO terminology. ATLAS evaluates several baselines. Keep these named, versioned and separate; do not switch atan/atan2 branches simply to improve error metrics.
3. **Fe versus FeO:** compare like quantities. Converting oxide-equivalent total iron to elemental Fe requires confirming what the original chemistry reports. Metallic iron and ferrous-only measurements complicate interpretation. Label units and chemical basis explicitly.
4. **Same spectral observable:** point-interpolated laboratory R750/R950 and band-response-integrated M³ values are related but different. Preserve both definitions where available, and quantify sensitivity rather than calling them identical. Candidate nominal channels are bands 9 (~750.44 nm) and 19 (~950.06 nm); verify the chosen observation's header.
5. **Specimen identity:** a soil, rock, size fraction, magnetic separate and parent-average chemistry are not interchangeable. Preserve full identifiers and the evidence for every association. Thesis-derived estimates must not become experimental labels.
6. **Version agreement:** pin the upstream dataset hash and model manifest together. Different training/deployment manifests can reference different dataset revisions; similar filenames are insufficient.

## Proposed first joint figure

Create two linked panels, using absolute reflectance rather than normalized or continuum-removed spectra:

- Apollo samples: x=R750, y=R950/R750; colour by measured chemistry and distinguish material/fraction. Show maturity in a second view or marker annotation when measured. Start with manually reviewed soil specimens, not all rocks and minerals pooled together.
- Actual M³ pixels: the same axes, a separately labelled symbol/cloud, deterministic sampling, valid required channels and full product/coordinate provenance. Do not colour them as measured FeO.

Show the original 1995 origin/rays as a reference. Record invalid ratios and exclusion reasons. The first overlay tests spectral-domain overlap; it does not establish orbital chemical accuracy. A subsequent predicted-versus-measured plot should report MAE, RMSE and bias on appropriate laboratory labels, grouping by Apollo parent whenever fitting or selecting models.

## Synchronize an interface, not two unrelated Git histories

Keep ATLAS responsible for reviewed laboratory data releases and m3-regolith responsible for orbital extraction. Agree on a small exchange package: CSV plus a JSON manifest with repository commit, file hash, units, spectral method and exclusion policy.

Laboratory rows need measurement ID, parent/subsample/fraction, material, spectrum source, R750/R950 definition, measured FeO or Fe basis, maturity, chemistry source/page, association scope and review status. Keep individual source claims available rather than only their average.

Orbital rows need product/version, source hash, zero-based row/column, one-based bands, actual wavelengths, raw R750/R950, NoData/BBL flags and extraction version. Location should carry the ancillary-version/alignment caveat. Never infer a laboratory sample match from an orbital coordinate alone.

## Meeting agenda and decisions to leave with

- First 5 minutes: show extraction method and evidence table; explain the LOC precision correction and remaining alignment/NASAView limitations.
- Next 10 minutes: have the professor identify the authoritative ATLAS release, direct-chemistry policy and maturity sources. Confirm which of the newer datasets supersedes earlier ones.
- Next 10 minutes: agree on 1995 Fe versus later FeO reproduction, point versus band-integrated reflectance, and an initial soil subset.
- Final 5 minutes: agree on the shared table, roles, three deliverables and a review date.

Ask: “Which chemistry claims and fractions should be our primary reference?” “Do we first reproduce 1995 total Fe, or evaluate the later FeO baseline separately?” “Can we use the direct subset and parent-linked subset as separate analyses?” “How should we resolve missing M³ bands 1–2 before applying the 74-band models?”

## Next three development tasks (proposed, not implemented)

1. Build and manually audit a small version-pinned Apollo exchange table, with individual chemistry claims and exact versus parent associations. Success: every included point traces to a spectrum and a defensible measurement source.
2. Generate a reproducible Apollo + actual-M³ Lucey-plane figure and export its plotted values, units, exclusions and provenance. Keep the original equation as a named baseline; no model tuning on this first figure.
3. Evaluate that baseline against reviewed chemistry, examine residuals versus maturity/material, and agree on the common valid-band policy before any ML transfer. Resolve ancillary alignment before geographic chemistry claims.

Zooniverse can support the first task through a small reviewed transcription/ambiguity pilot. A GUI is useful later, but neither is a substitute for settling the data definitions in this meeting.

## Checks performed during this review

- `PYTHONPATH=src python3 -m pytest -q`: 62 passed; one joblib physical-core-detection warning with logical-core fallback. Python 3.11.9.
- Initial `.venv-stage1/bin/python -m pytest` attempt could not run because pytest is not installed in that environment. No dependencies installed.
- `git diff --check`: passed before these notes; repeated after writing.
- Inspected local branch/status, upstream commits, code, reports, manifests and directory presence. No source extraction, full-file rehash, model training or NASAView comparison performed today.
- No original data, advisor code, historical results or pipeline code changed. No commit, push, pull or repository merge performed.

## Pinned upstream references

- [Our current GitHub README](https://github.com/maxmedina18/m3-regolith/blob/f82e97dfc8a18c0420ef5dc5ad9888412102413c/README.md)
- [ATLAS source extracts](https://github.com/zyskin/ATLAS/blob/b1d6f395339595af23064746ac6c86f3a5c1ad16/M3_RELAB_Atlas_Crosswalk_v1/data/source_extracts/README.md)
- [ATLAS combined dataset manifest](https://github.com/zyskin/ATLAS/blob/b1d6f395339595af23064746ac6c86f3a5c1ad16/M3_RELAB_Atlas_Crosswalk_v1/data/ml_combined_v2/m3_feo_isfeo_ground_truth_v2_manifest.json)
- [ATLAS laboratory-to-M3 manifest](https://github.com/zyskin/ATLAS/blob/b1d6f395339595af23064746ac6c86f3a5c1ad16/M3_RELAB_Atlas_Crosswalk_v1/data/relab_m3_v1/relab_m3_manifest.json)
- [ATLAS v3 models and restrictions](https://github.com/zyskin/ATLAS/blob/b1d6f395339595af23064746ac6c86f3a5c1ad16/M3_RELAB_Atlas_Crosswalk_v1/m3_feo_ml_v3/README.md)
