# Zooniverse RELAB pilot — progress checkpoint

**Date:** November 26, 2026. **Status:** initial ten-subject checkpoint complete;
no production expansion, API integration, upload, commit or push.

The complete supplied specification is preserved verbatim in
[zooniverse_master_plan.md](zooniverse_master_plan.md). Its SHA-256 is
`f3887ccc962c6f875c518837695f121cb949b0c97814d7fb13de5266e21b967c`.
The user's narrower execution instruction controls this session: the later phases
in that specification are future work, even where its closing text says continue.

## What we accomplished, simply

We converted ten existing, real Apollo laboratory reflectance measurements into
consistent graphs suitable for a small Zooniverse usability experiment. Each graph
represents a different Apollo parent sample. We retained the underlying numbers,
source files, specimen descriptions, chemistry associations and calculations in a
separate research index. Volunteers would receive only a graph and an opaque ID.

The software now performs the selection, calculations, plotting, manifest creation
and integrity checks in one command. It does not establish that people can estimate
FeO from these graphs. It also does not establish that the associated chemical
measurements describe exactly the same fraction as each laboratory spectrum.

**Authoritative successful output:**
`results/zooniverse/2026-11-26_relab_pilot_v2/`.

## Repository audit and reuse

Working directory: `/Users/max/Developer/m3-regolith`.
Branch: `main`; HEAD: `86e1c7b61a5dd8c3b552e2e266ebb773900660ac`.
No branch switch or Git history change was made. The local checkout contains newer,
untracked research files than the committed repository; those were preserved.

Required context exists: `AGENTS.md`, `docs/M3_CODEX_MASTER_CONTEXT.md`,
`docs/ADVISOR_STAGE1_INSTRUCTIONS.txt`, and `README.md`.
The root README describes the earlier provisional calibration; this pilot explicitly
uses the November 23 implementation and not `src/lunar_m3/feo.py`.

| Existing component | Evidence and reuse |
|---|---|
| `scripts/apollo/build_inventory.py` | Rerun unchanged with an output-directory override; four derived CSVs match historical SHA-256 hashes exactly. |
| `results/apollo_inventory/2026-11-23/` | Discovery inventory, parent associations, review queue and individual chemistry claims. |
| `scripts/apollo/test_lucey1995.py` | Reused unchanged XML-aware parser, equation, chemistry screen and parent-median diagnostic. |
| `scripts/apollo/fetch_lucey_subset.py` | Existing pinned, cache-aware downloader retained; not run because every required native file is cached. |
| `data/reference/atlas_2026-11-23/lucey_subset/` | 94 cached TAB/XML/chemistry files checked against recorded SHA-256 and Git blob hashes. No downloads. |
| `results/lucey1995/2026-11-23_reviewed/` | Comparison baseline; numerical tables, exclusions and metrics exactly reproduced in a new directory. |
| `docs/research/2026-11-23_apollo_lucey_explanation.md` | Existing methods and scientific limitations retained. |
| `scripts/zooniverse/build_pilot.py` | Existing orbital pilot supplied useful plotting/separation conventions. Its M³ loader and micrometre plotting were not appropriate for native RELAB nanometre data. It remains unchanged. |
| `results/zooniverse_pilot/2026-11-19/` | Earlier 30-subject orbital usability pilot, separate from these laboratory subjects. No remote upload state was queried. |

The new package is an adapter around the working research scripts, avoiding a
second equation or parser implementation. It requires this checkout and its local
research assets; installing only the current package wheel is insufficient. Several
dependencies are still untracked. Any later publishing task must review those
dependencies rather than committing only the new entry point.

## Data provenance and counts

All source associations come from ATLAS commit
`b1d6f395339595af23064746ac6c86f3a5c1ad16`, preserving the November 23 snapshot.
This is a pinned mirror of RELAB-derived records, not a fresh independent PDS download.

Reproduced inventory counts:

| Population | Count |
|---|---:|
| Atlas parent records | 2,697 |
| RELAB measurements | 1,437 |
| Atlas parents with spectra in this export | 124 |
| Recorded wavelength extrema bracketing 750/950 nm | 1,130 |
| FeO-labelled measurements / parents | 523 / 107 |
| Upstream direct-association measurements / parents | 105 / 33 |
| Unconsolidated-mixture candidates | 35 |
| Excluded because of unresolved chemistry-note discrepancies | 22 |
| Screened measurements / parents | 13 / 10 |
| New volunteer subjects / distinct parents | 10 / 10 |

The 1,130 range-bracketing count is catalog metadata, not proof of exact valid
750/950 nm samples. The ten selected native curves were actually parsed and checked.

The existing exclusions are unchanged: `cqls65` links spectrum 61221,115 to chemistry
notes naming 12065; 21 curves associated with 62231,14 link to notes naming 62230.
The second discrepancy could reflect a documented catalog relationship, but it
has not been resolved. We neither correct nor reinstate these records.

Selection sorts by parent, then measurement ID, retaining the first measurement
per parent. It does not select based on predicted or reference abundance:

| Measurement | Parent | Specimen |
|---|---|---|
| c1ls50 | 14141 | 14141,141 |
| c1ls54 | 14148 | 14148,178 |
| c1ls59 | 15261 | 15261,208 |
| c1ls58 | 15301 | 15301,329 |
| c1ls60 | 15601 | 15601,340 |
| c1ls57 | 68501 | 68501,601 |
| c1ls55 | 69961 | 69961,144 |
| c1ls53 | 71501 | 71501,5 |
| c1ls56 | 75080 | 75080,43 |
| c1ls51 | 79221 | 79221,91 |

The alternative measurements `c2ls57`, `c2ls53`, and `c2ls51` remain in the
13-spectrum diagnostic but were not made into duplicate-parent pilot subjects.
This is a usability selection, not a statistically representative sample or a
training/test partition.

`c2ls34` was investigated in the inventory: specimen 12002,440, material **Rock**,
subtypes **Nonparticulate|Chips**, upstream FeO claim 21.66 wt%. It is outside the
unconsolidated-mixture rule. Its native retrieval/parser test is deferred rather
than introducing a rock into a soil-reference set or downloading unrelated data.

## Numerical method and interpretation

The existing XML parser reads byte offsets, record lengths, field locations and
explicit `nm` units. The new adapter rejects negative reflectance, unsupported
multiple segments, truncated records and unhandled special constants. Existing
finite-value and strictly increasing wavelength checks are retained. Invalid data
are rejected, not imputed. Exact native 750 and 950 nm points are required.

The unchanged calculation is:

```text
ratio = R950 / R750
theta = -atan((ratio - 1.26) / (R750 - 0.01))       # radians
predicted elemental Fe (wt%) = 17.83 * theta - 6.82
conditional FeO equivalent = predicted Fe / (55.845 / (55.845 + 15.999))
```

R750 must exceed 0.01; target values must be finite and nonnegative. We use no
atan2 substitution, angle wrapping, coefficient refitting or clipping of predictions.
The curve is not normalized, smoothed, interpolated or continuum-removed.

The conversion to FeO equivalent assumes the chemical reference reports total iron
as FeO. That reporting basis is still unverified. Predictions and upstream chemistry
claims remain separate fields. Parent maturity claims remain distinct from
exact-specimen evidence. Coordinates are blank where absent; no landing-site
coordinate has been substituted for specimen location. Native descriptions retain
documented stations and locations such as Station 9a near Hadley Rille for c1ls60.
Missing grain-size metadata are left blank, not inferred from a parent or neighbor.

The **full reproduced 13-spectrum diagnostic**, using equal-weight medians for its
10 parents, yields the same conditional results as November 23:

| Metric | FeO-equivalent percentage points |
|---|---:|
| MAE | 3.0139080177 |
| RMSE | 3.3112226810 |
| Bias, predicted minus reference | +3.0139080177 |
| Maximum absolute error | 6.3880913967 |

These are not newly calculated performance metrics for the selected ten-curve subset,
and not an independent holdout result. Reusing the same implementation and inputs
establishes reproducibility. It does not independently validate the calibration,
chemical associations, maturity correction, NASAView extraction or M³ orbital transfer.

## Graphs and artifacts

All ten upload images are **1200 × 720 PNGs**, with a white background, blue curve,
750/950 nm markers and common axes: **300–2600 nm**, reflectance **0–0.3986928**.
Each contains all **461 native points**, spaced at 5 nm: **4,610 points** in total.
The shared reflectance limit includes 8% headroom above the maximum; it clips no
valid measurement. The arrays handed to Matplotlib were checked for exact equality
with native arrays. Line segments are display connections between points, not
additional interpolated measurements.

| Artifact below the successful batch folder | Use |
|---|---|
| `upload/*.png` | Ten volunteer images, using opaque IDs. |
| `upload/manifest.csv` | One image filename and `#subject_id` per subject; no chemical answers. |
| `research_only/subject_index.csv` | Specimen/parent IDs, geometry, descriptions, grain fields, source URLs/hashes, continuous predictions, chemistry, review status and pending categories. |
| `research_only/native_spectra.csv` | Complete numerical spectra for the ten subjects. |
| `research_only/chemistry_associations.csv` | Individual upstream chemical/maturity claims and their scopes. |
| `research_only/exclusions.csv` | The 22 preserved diagnostic exclusions. |
| `research_only/graphs/*.png` | Separate annotated researcher versions. Never upload these as blind subjects. |
| `research_only/contact_sheet.png` | All ten curves for review. |
| `research_only/lucey_plane.png` | R950/R750 versus R750 for these ten subjects, with the original origin. |
| `research_only/inventory_reproduction/` | Fresh inventory reproduction and evidence. |
| `research_only/lucey_reproduction/` | Fresh full 13-spectrum diagnostic, parent medians and plot. |
| `research_only/upload_plan.json` | Local image/metadata representation for future client work; not a REST payload or API integration. |
| `provenance/config.json` | Effective settings, including common reflectance limits. |
| `provenance/manifest.json` | Authoritative batch command, versions, code/input hashes and native source URLs. |
| `provenance/batch_report.json` | Counts, eligibility decisions, numerical reproduction and runtime. |
| `provenance/checksums.sha256` | Output checksums, excluding the checksum list itself. |

The reused scripts' nested provenance retains their historical hard-coded command
strings. The **outer** `provenance/manifest.json` is authoritative for this run:
the adapter overrides only output locations and input base paths in memory.
Original source files and historical results were not rewritten.

Runtime after font-cache initialization: **18.63 seconds**. The initial successful
batch occupied **4,194,341 bytes**, including reproduced inventories and diagnostics;
the upload folder occupied **531,002 bytes**. The largest volunteer image was
**55,605 bytes**. Later checkpoint/validation notes may slightly increase total size.
The raw subset manifest has no acquisition timestamp; this missing provenance is
explicitly recorded rather than invented. No acquisition occurred this session.

## Validation performed

- All 94 cached native/chemistry files pass their stored SHA-256 and Git blob checks.
- Four reproduced inventory CSV hashes match the historical files exactly.
- Five reproduced diagnostic files match exactly: per-spectrum table, parent table,
  native spectra, exclusions and metrics. This includes all 5,993 native points in
  the full 13-spectrum baseline, not just the plotted subset.
- Ten subjects, ten distinct measurements, ten parents; every manifest PNG exists.
- Upload folder contains only its manifest and the ten PNGs; columns are allowlisted.
- PNG decoding, dimensions, image-to-index hashes and output checksums pass.
- Viewed the complete ten-curve contact sheet and representative volunteer and
  research c1ls60 images; labels/markers are readable and the full curves visible.
- Targeted tests: **27 passed**, comprising 21 new pilot tests plus 6 existing
  frozen-equation tests. Full repository suite: **89 passed**.
- `git diff --check`: passed. No dependency installation.

Tests cover fixed-width XML parsing, exact wavelength targets, unit rejection,
nonfinite/negative reflectance, truncation, missing grain metadata, duplicates,
previous exclusions, material/identity/geometry gates, unique-parent selection,
selection shortfall, plotting, clipping refusal, answer leakage, extra upload files,
image tampering and refusal to overwrite results. Synthetic fixtures exist only
inside tests; actual pilot images contain real RELAB data.

Environment: Python **3.11.9**, NumPy **2.4.4**, Matplotlib **3.10.8**, Pillow **12.2.0**.
The full suite emitted one existing joblib warning about detecting physical cores;
it fell back to logical cores. No tests failed.

The first attempt, `results/zooniverse/2026-11-26_relab_pilot/`, stopped on missing
grain-size XML metadata. It is an incomplete run, not an upload package. It remains
separate, marked failed, and was not overwritten. The correction and regression
test are included in the successful v2 run.

## Manual upload compatibility and scientific gates

The manifest follows the official [Zooniverse CSV conventions](https://help.zooniverse.org/getting-started/example/):
one row per subject, image filename and a separate identifier. Only the opaque
identifier uses the hidden-field prefix; no chemical answer is sent, even as hidden
metadata. These prefixes are display controls, not a security boundary.

The official [image guidance](https://help.zooniverse.org/transcription-project-guide/project-data/)
states a 1 MB image limit. Every image is below our stricter 600,000-byte budget.
These documentation and file checks establish offline format compatibility.
Live Project Builder acceptance, account quotas and project permissions have not
been tested. No upload occurred.

After explicit upload authorization, use Project Builder **35904 → Subject Sets**,
create a private pilot set, and select the ten PNGs plus `upload/manifest.csv`
together. Check that exactly ten one-image subjects appear before associating the
set with workflow **33410**. Do not upload the whole batch directory or the research
index. Confirm the account/project IDs first; they are user-supplied configuration,
not remotely verified in this session.

Abundance category thresholds and suitable training references are not approved.
The chemistry, Lucey and volunteer category fields all remain `pending`; no category
rays or fabricated answer key were created. Review tutorial/Field Guide examples
and choose parent-disjoint training/evaluation groups before an abundance experiment.
The present ten subjects are a usability pool, not established gold-standard cases.

The platform supports [classification and subject exports](https://help.zooniverse.org/next-steps/data-exports/).
After a future authorized pilot, retain both exports plus the workflow version, and
join through the opaque IDs. Export parsing, consensus and bucket generation are
**not implemented in this checkpoint**. No volunteer responses exist in this batch.

## Remaining work, in priority order

1. Review chemistry reporting basis, original analytical references, grain fractions,
   the two excluded identity discrepancies and the full Lucey paper/photometric
   conventions. Only three parent maturity claims are available; do not claim a
   maturity-independence test. These 1990s measurements are newly organized data,
   not newly acquired modern laboratory measurements.
2. Agree on reference criteria, thresholds, tutorial and scientific task. Decide
   whether abundance categories or spectrum quality/feature annotation are the
   appropriate first volunteer experiment. Deliberately select expert-reviewed
   noisy/ambiguous cases later; this batch is not noise-enriched.
3. After reviewing this checkpoint, authorize the next bounded tier/batch and a
   project-specific private upload test. Production expansion requires a separate
   eligibility policy; this command intentionally refuses counts above ten.
4. Implement an optional uploader, ledger and export/consensus processing only in
   a subsequent authorized phase. The existing downloader can be reused for missing
   pinned files, but the new builder is deliberately cache-only and fails if inputs
   are missing. Wider discovery/parsing, interpolation and multiple segments are
   not implemented here.
5. Orbital transfer remains separate: resolve photometry, spectral response, spatial
   mixing and RFL/LOC/OBS ancillary alignment before interpreting M³ predictions
   geographically. Do not map laboratory specimen classifications onto lunar pixels.

## Exact commands and continuation

From the repository root, read the saved plan and this checkpoint; do not resubmit
the entire specification. No command below uploads data or modifies source inputs.

Revalidate the completed package without generating anything:

```bash
cd /Users/max/Developer/m3-regolith
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 scripts/zooniverse/build_batch.py --output results/zooniverse/2026-11-26_relab_pilot_v2 --validate-only
```

Reproduce ten graphs in a **new, unused** directory when needed:

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 scripts/zooniverse/build_batch.py --count 10 --output results/zooniverse/2026-11-26_relab_pilot_repeat
```

Tests executed this session:

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 -m pytest -q tests/test_zooniverse_relab_batch.py tests/test_lucey1995_diagnostic.py
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 -m pytest -q
git diff --check
```

New source/config/test files:
`src/lunar_m3/zooniverse/__init__.py`, `src/lunar_m3/zooniverse/relab_batch.py`,
`scripts/zooniverse/build_batch.py`, `configs/zooniverse_relab_pilot.json`,
`tests/test_zooniverse_relab_batch.py`.
New documentation: this checkpoint and the verbatim master plan.
Only existing tracked-file edit: `.gitignore`, adding the new generated batch root
so images and research answer metadata remain local. Historical scripts and data
remain unchanged. No unrelated cleanup was attempted.

**Stop here.** No larger batch, automatic API integration, live upload, public
launch, commit or push is authorized by this checkpoint task.

## Independent verification and GitHub checkpoint continuation

The subsequent user request authorized independent PDS verification and a GitHub
checkpoint, superseding the earlier no-commit/no-push stop for this scoped task.
All twenty original PDS TAB/XML hashes, ten specimen identities, 4,610 spectral
pairs, graph plotting arrays and exact Lucey predictions agree. Maximum numerical
difference is zero. See ../validation/2026-11-26_relab_pds/README.md for evidence,
limitations and clean-checkout commands. No larger batch or live upload is authorized.
The new prepare_inputs.py restores pinned dependencies without publishing datasets.

Checkpoint validation: 89/89 tests pass both in the working repository and in an
isolated export containing only staged/tracked files. The clean export downloaded
its pinned inputs independently, regenerated its baselines, built ten subjects,
and produced byte-identical upload PNGs and manifest. No untracked dependency was
copied into that test directory. Python 3.11.9 with the project's dependencies was
used explicitly: the initial temporary-directory attempt selected a system Python
with missing certificates and pytest; TLS verification was never disabled.
`git diff --check` and staged whitespace checks pass. The existing `main` branch
and `origin/main` matched before the checkpoint commit. Unrelated local files
remain untracked and unchanged. Bulk data and private research indexes are ignored.

## Classification feedback checkpoint — first actual export

Implemented local CSV processing only. No API integration, new graph generation,
production expansion, independent PDS rerun, commit or push was performed.

Input: `mapping-moon-iron-classifications.csv` in Downloads. It contains private
volunteer identifiers/IP fields; neither the source nor its local preserved copy
is intended for Git. The feedback output root is ignored, as is the named export.
The complete raw file is preserved byte-for-byte alongside row-level dispositions.
Do not force-add feedback outputs or publish voter hashes; hashes are not anonymization.

Authoritative output: `results/zooniverse_feedback/first_export_v2/`.
The initial `first_export/` attempt treated the export's ` UTC` timestamp suffix
as malformed. It is superseded by v2; no source records were lost or rewritten.
The timestamp parser now accepts both that actual format and ISO timestamps.

### Actual findings

- 15 original rows; workflow 33410, exact version string 12.15, task T0.
- All 15 have explicit `live_project: false`; none are scientific votes.
- Three rows concern demonstration subject 127431128, filename c1ls60.png.
  This older image is not silently merged with the verified pilot's c1ls60 subject.
- Twelve rows concern the ten verified pilot subjects. Two are repeat votes from
  the same registered voter on the same subject; ten unique test votes remain.
- All ten opaque IDs and image filenames join to the original subject index.
  Original images pass their research-index SHA-256 checks. The join-audit table
  preserves each mapping to measurement, Apollo parent and specimen.
- Each pilot has one retained test vote. All ten scientific rows and all ten test
  consensus rows are pending with the default minimum of three votes.

### Decisions and scientific boundaries

The defaults are **three unique voters** and **0.67 agreement**. These are adjustable
operational pilot settings, not validated performance criteria or FeO concentration
thresholds. Two votes out of three are below 0.67. Ties, insufficient votes and
insufficient agreement remain pending. An explicit majority of 'Unable to determine'
can yield uncertain; lack of consensus is not silently relabelled uncertain.

The five workflow answers map literally to high, intermediate, low, uncertain and
poor_quality. They are volunteer judgments, not measured chemistry. No concentration
boundaries, Lucey coefficients, maturity assumptions or calibration values changed.

Exact duplicate classification IDs count once. Conflicting records with the same
ID are quarantined. Earliest complete classification per registered voter, subject
and stream counts; later votes remain in the audit as duplicates. Anonymous records
are held unresolved because IP addresses are not reliable individual identities.
Malformed JSON, missing/unknown answers, incomplete rows and unknown live status
are excluded with explicit dispositions. Explicit expert/gold records are test-only.
Unflagged researcher activity in a future live export cannot be detected reliably
without an additional researcher-supplied exclusion list.

### Outputs and how to use them

- `raw_classifications.csv`: untouched private original export.
- `individual_classifications.csv`: every source row, join, stream and disposition.
- `subject_join_audit.csv`: ten original metadata mappings and platform IDs.
- `consensus_results.csv`: separate scientific/test rows for every pilot subject,
  counts, agreement, category and pending reason.
- `unresolved_subjects.csv`: pending rows needing more eligible classifications.
- `classification_summary.json`: filters, counts, deduplication policy, thresholds,
  input/index/code hashes and limitations.
- `scientific/` and `test/`: separate graph-copy collections, each with high,
  intermediate, low, uncertain, poor_quality and pending subfolders. Currently
  only pending contains images. Source graphs remain unchanged. Empty category
  folders are intentional, not a failed categorization.

Demonstration records remain separately marked in the audit/raw file. No demo
image was copied because it is outside the verified subject set. Graph copies
are merely an organizational aid, not additional independent observations.

Reprocessing always requires a fresh output directory; it never appends votes to
prior results. Repeated processing of the same complete export produces identical
consensus tables. For a later export, process its full records as a new run rather
than concatenating existing consensus counts.

### Commands and validation

```bash
PYTHONPATH=src python3 scripts/zooniverse/process_exports.py --classifications "$HOME/Downloads/mapping-moon-iron-classifications.csv" --output results/zooniverse_feedback/next_run --minimum-votes 3 --agreement 0.67
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 -m pytest -q tests/test_zooniverse_feedback.py
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 -m pytest -q
 git diff --check
```

The default demonstration ID is 127431128; additional `--demo-subject-id` options
can quarantine other known demonstration subjects. Workflow/version/task are fixed
for this checkpoint to prevent accidental mixing with a changed experiment.

New code: `src/lunar_m3/zooniverse/feedback.py` and
`scripts/zooniverse/process_exports.py`. Tests: `tests/test_zooniverse_feedback.py`.
The tests cover the actual timestamp format, exact workflow filters, malformed JSON,
wrong tasks, image/identity disagreement, demonstration separation, repeated and
conflicting records, unknown live status, anonymous identities, consensus/ties,
copy organization, raw preservation, rerun determinism and overwrite refusal.

Remaining: obtain an approved live-science protocol and sufficient distinct eligible
votes before interpreting consensus. Do not promote this all-test export to chemical
ground truth. Stop at this processing checkpoint; no upload, commit or push.

Validation result: **108/108 repository tests passed**, including **19 new feedback
regression cases**. `git diff --check` passed; Git ignore checks confirm the raw
feedback copy is excluded. One existing joblib physical-core detection warning
fell back to logical cores. No dependencies were installed.

## Phase III — expanded infrastructure (November 26, 2026)

Starting commit: `26ae7698ba60c44c304337c7c35bbb1467210fb0`.
This continuation authorizes expanded local processing, but no commit, push,
Zooniverse API integration, live upload, publication or orbital transfer.

### Population policy and implementation

The original pilot remains unchanged. The existing entry point now accepts
`--population pilot|screened|direct|exploratory`; `pilot` retains the original
one-per-parent selection and defaults. The expanded path accepts distinct
measurements of a shared parent, records parent IDs, and never promotes them to
independent chemical assays. `screened` is restricted to the previous 13 candidates;
`direct` requires an upstream direct claim; `exploratory` permits other linked
spectra. Every retained row separately records its reference status.

For this expansion, the chosen policy requires an Atlas-parent association,
native wavelengths within 300–2600 nm covering 750/950, explicit nm units, a single
supported spectral segment, finite/nonnegative reflectance, strictly increasing
wavelengths, exact native target values, and the original Lucey supported domain.
All 22 historical chemistry discrepancies remain excluded. Rocks and minerals may
appear in the exploratory population; this does not establish applicability of a
soil calibration to those materials. No calibration refitting or concentration
thresholds were introduced. Negative model predictions are not clipped.

`expanded.py` reuses the existing parser, equation and renderer. The retrieval cache
stores original TAB/XML bytes, retrieval dates, URLs, SHA-256 and pinned Git blob
checks. Downloads use bounded concurrency, retries and partial-file replacement.
Interrupted runs reuse completed verified source files; corrupted caches fail
rather than silently substituting data. Failure records persist separately.
Independent PDS files are retrieved from the archive's directory listings, parsed
with whitespace-separated declared records and compared to every native pair.
Absent/ambiguous PDS locations and numerical or identity disagreements exclude a
measurement from this verified batch. Failed eligibility is not a fabricated model
prediction. All available source files remain in the private cache.

Graphs retain the white background, blue absolute-reflectance curve, nanometres,
750/950 markers, opaque IDs and 1200×720 dimensions. Each batch uses a common
reflectance scale with headroom; larger diverse batches can have a different
upper limit from the original pilot. Nothing is normalized or smoothed. Every
render checks its plotted arrays against native data, and every upload PNG is
checked for dimensions, size, hash and manifest membership. Contact sheets are
research-only. CSVs retain material, specimen, parent, source geometry, collection
text, grain fields, chemistry scope and conditional predictions. Source XML retains
native grain units; these must be consulted when interpreting grain fields.

### Scalable feedback

Workflow ID/version/task are configurable with the old defaults preserved.
Demonstration exclusions can be replaced or disabled explicitly with
`--no-demo-exclusions`. UTC normalization precedes chronological deduplication;
naive timestamps are rejected. Vote aggregation and subject-link lookup use grouped
indexes instead of scanning all classifications for each subject. The ten-subject
restriction is removed. Test/scientific streams, private raw preservation, missing
identity handling and configurable vote/agreement thresholds remain intact.

### Commands

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 scripts/zooniverse/build_batch.py --population exploratory --count 100 --workers 8 --output results/zooniverse/2026-11-26_expanded_100
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 scripts/zooniverse/build_batch.py --validate-only --output results/zooniverse/2026-11-26_expanded_100
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 scripts/zooniverse/build_batch.py --population exploratory --count 1000 --workers 8 --output results/zooniverse/2026-11-26_expanded_1000
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 -m pytest -q
```

Use a fresh output directory for any future regeneration. Cache location:
`data/reference/relab_expanded/`, ignored by Git. The pinned inventory has 1,437
measurements; these rules yield 956 catalog candidates before native/PDS checks.
A target of 1,000 or 10,000 is a requested ceiling, never permission to duplicate
measurements or weaken eligibility. More sources or an explicitly reviewed
population policy would be needed to approach 10,000 unique eligible measurements.

The first 100 run passed independent verification for 45,387 native pairs across
36 parents: 53 unconsolidated mixtures, 38 rocks, 9 minerals. Maximum numerical
difference is zero. Runtime was 60.94 seconds; output size before the report was
7,686,439 bytes. Full material/geometry breakdown and source evidence are in each
batch's `provenance/report.json` and `provenance/sources.json`.
A provenance-only edit occurred during that first run; its loaded source snapshot
and an explicit execution note are preserved in its provenance folder. The
1,000-target run starts from the completed source version.

Validation so far: 115 tests passed, including configurable workflows, UTC offset
ordering, 3/10/12-subject feedback fixtures, cached-source corruption detection,
retry failures and selection beyond ten parents. The existing joblib physical-core
warning falls back to logical cores. Final expanded-run results follow below.

### Completed expanded-run results

The 1,000-target run completed with **949 unique measurement graphs from 118
parents**, rather than filling the quota artificially. All **344,737 native
wavelength/reflectance pairs** match independently retrieved PDS measurements
exactly; maximum difference is **0**. All **1,898 accepted TAB/XML source files**
are byte-identical between PDS and the pinned ATLAS copies. Source fidelity does
not establish independently measured FeO labels or applicability of the Lucey
calibration to every material.

| Material | Measurements |
|---|---:|
| Unconsolidated Mixture | 630 |
| Rock | 283 |
| Mineral | 33 |
| Amorphous | 3 |

There are **32 geometry combinations**; 691 spectra have 30/0/30-degree geometry.
All stored incidence/emission values were checked against native XML with zero
mismatches. Full geometry counts are in the batch report. Reference-status counts:
13 previously screened candidates, 57 additional direct-claim review candidates,
and 879 exploratory non-reference measurements. These are separate scientific
populations even though the same graph renderer can display all of them.

The unchanged model produces **32 negative elemental-Fe predictions** in this
expanded set. They remain in the private index as diagnostic outputs. No clipping,
refitting or abundance-category labeling was applied. This reinforces that this
is an exploratory dataset, not a validated chemical map or gold-standard task.

The 1,437-record inventory was reduced by: 395 records outside the chosen comparable
wavelength window, 64 without an Atlas-parent association, the 22 preserved chemistry
exclusions, and seven strict inventory/specimen-name mismatches. The last seven are
`c1ls12`, `c2ls12`, `rc1ls12`, `rsc1ls12`, `s1ls12`, `s2ls12`, `sc1ls12`: the XML
contains two spaces before "pyroxene separate" where the inventory has one.
This is a literal string mismatch, not evidence of seven different physical samples.
A reviewed whitespace-normalization policy could admit these later, but this run
did not silently alter its identity rule. No eligible spectra were duplicated.

Runtime: **607.74 seconds**. Generated output storage before the report and later
context notes: **66,416,489 bytes**. The maximum volunteer PNG is **55,241 bytes**;
all 949 PNGs are 1200×720. There are 48 research contact sheets. Representative
first-pilot and final-expanded sheets were visually inspected. All image/manifest
membership, checksum, dimension and output-integrity checks passed. Numerical
checks cover every plotted native point, not merely representative screenshots.
The 100-subject run is a subset of the 949 run; they are not 1,049 unique spectra.

Completed output roots:

- `results/zooniverse/2026-11-26_expanded_100/`
- `results/zooniverse/2026-11-26_expanded_1000/` (actual count: 949)

Each root has a README, upload manifest/PNGs, research index (including continuous
predictions), native spectra, chemistry associations, eligibility ledger, paginated
contact sheets, source provenance, checksum manifest and report. Supplemental runtime
context records the exact commands, software versions and inventory hash.
All raw/cache and generated subject data remain ignored by Git.

To recheck the completed larger package without downloading or rendering:

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 scripts/zooniverse/build_batch.py --validate-only --output results/zooniverse/2026-11-26_expanded_1000
```

For a **future actual export** from this batch, use the corresponding index, not
the old ten-subject index. Example (replace the private export filename):

```bash
PYTHONPATH=src python3 scripts/zooniverse/process_exports.py --classifications "$HOME/Downloads/future-export.csv" --pilot results/zooniverse/2026-11-26_expanded_1000 --output results/zooniverse_feedback/future_expanded_export --workflow-id 33410 --workflow-version 12.15 --task-id T0 --minimum-votes 3 --agreement 0.67
```

Do not run that example against an invented export or treat these unuploaded graphs
as already classified. Adjust workflow settings only to match the actual export.
Further work requires scientific review of identity normalization, chemical reporting
basis, materials, geometry, reference examples, thresholds and parent-grouped
training/evaluation. The infrastructure accepts larger requested counts, but this
inventory and eligibility policy cannot supply 1,000–10,000 unique eligible records.
No API uploader, public project, lunar atlas or orbital transfer was implemented.

Final checkpoint: **115 regression tests passed** and `git diff --check` passed.
No dependency installation, commit or push. Original ten-subject data, historical
PDS evidence and raw volunteer exports were not modified.
