# M³ Lunar Spectroscopy — Codex Master Research Context

**Updated:** 2026-11-11
**Status:** Living project context; do not treat preliminary analyses as verified science.
**Project:** Moon Mineralogy Mapper (M³) hyperspectral lunar regolith research, Apollo ground truth, FeO mapping, and citizen-science task development.

> **For Codex:** Read this document before planning changes. Inspect the actual repository and source data before asserting that anything exists or works. This document combines user-reported historical progress, advisor directions, and the attached official stage-1 extraction instructions. It is not a substitute for executable tests or provenance records.

## Current checkpoint — 2026-11-11

The advisor extractor has been received and remains unchanged. Its recorded
SHA-256 is `d190296d0ab7c7d61754c32857354b5342e4622738077e5637738ab2215ba855`.
The earlier October 12 attachment blockage is historical, not a current blocker.
See [the documentation index](README.md) and [repository synchronization brief](meetings/2026-11-11_repository_sync_brief.md).

Recorded evidence: original/advisor 11-pixel comparison; advisor GDAL/memmap
99-table hash agreement and 2,310 sampled source checks in
`docs/validation/2026-10-12_stage1/`; separate 111-pixel GDAL evidence is local
and untracked under `results/gdal_validation/`. These records are not new runs.
The current reader preserves Float64 LOC. Seven Stage-1 input files were observed
colocated locally on November 11; availability must be rechecked on other machines.
NASAView numerical comparison and V01/V02/V03 ancillary alignment remain open.

ATLAS now has newer datasets; the October counts below are historical, not the
current inventory. The inspected upstream manifest reports 523 FeO-labelled
spectra/107 parents, including 105 direct-chemistry spectra/33 parents. These are
upstream claims requiring specimen/source review, not new independently verified
assays. Pin a dataset version and distinguish chemistry scopes before integration.

## 1. Research objective and three assignments

**Overall objective:** Establish a scientifically defensible workflow linking M³ orbital reflectance measurements to laboratory lunar spectra and Apollo sample chemistry, especially FeO, and build understandable tools for validation, exploration, and citizen science. Distinguish **orbital pixels**, **laboratory specimens/subsamples**, and **Apollo parent samples**; they are not interchangeable ground-truth observations.

### Assignment 1 — Learn to extract M³ data (ongoing; highest immediate technical priority)

1. Understand M³ PDS/ENVI products and metadata.
2. Run the advisor-supplied `M3_stage1_extractor_v2.py` **unchanged** on the prescribed snapshot, after obtaining the `.py` file through an approved channel. The initial attachment blockage is resolved; consult the dated comparison evidence rather than assuming a new run has occurred.
3. Independently check source-pixel numerical values against NASAView, including coordinate/indexing conventions, missing values, band order, byte order, and data orientation.
4. Compare the supplied extractor against our own independent Python extractor. Improve our own code only in its own branch/module, with regression tests and documented design decisions.
5. Deliver manifests, data dictionary, sampled numerical comparison table, exact commands, software versions, runtime, warnings, and open issues.

### Assignment 2 — Apollo laboratory ground truth (ongoing)

1. Link spectral reflectance curves to FeO and/or mineralogical measurements using RELAB and Lunar Sample Atlas.
2. Audit provenance, sample identity, sample component, measurement method, units, and confidence of joins.
3. Expand coverage using Adams legacy reflectance data, while treating legacy-ID reconciliation and thesis-derived FeO / IS values as uncertain until verified.
4. Construct a conservative, reproducible machine-readable dataset with explicit missingness and review flags.

### Assignment 3 — Zooniverse citizen science (start ASAP)

Develop **useful, scientifically bounded** citizen-science classification tasks around spectra, FeO evidence, and uncertain crosswalks. Prototype a private/draft project, obtain collaborator approval before publishing, and evaluate feasibility and agreement on a small gold-standard dataset. Do not create shared accounts or publish anything without authorization; use individual collaborator accounts and project roles where supported.

## 2. Source of truth and project links

- Our independent extractor/pipeline repository: https://github.com/maxmedina18/m3-regolith
- Advisor/collaborator working crosswalk and scripts: https://github.com/zyskin/ATLAS
- M³ PDS archive: https://planetarydata.jpl.nasa.gov/img/data/m3/
- M³ archive/product SIS: https://pds-imaging.jpl.nasa.gov/documentation/M3_ARCHSIS.PDF
- NASAView: https://pds.nasa.gov/tools/nasa-view.shtml
- Lunar Sample Atlas: https://www.lpi.usra.edu/lunar/samples/atlas/
- Atlas compendium example: https://www.lpi.usra.edu/lunar/samples/atlas/compendium/10003.pdf
- RELAB PDS search: https://pds-speclib.rsl.wustl.edu/search.aspx?catalog=RELAB
- RELAB chemistry example: https://pds-speclib.rsl.wustl.edu/measurement.aspx?lid=urn:nasa:pds:relab:data_reflectance:bir1lr154
- Adams legacy spectra: https://sites.brown.edu/relab/adams-diffuse-reflectance-0-35-2-5-microns/
- Adams crosswalk (provisional): https://github.com/zyskin/ATLAS/blob/main/M3_RELAB_Atlas_Crosswalk_v1/data/adams_id_lists/adams_atlas_crosswalk_validated.csv
- Zooniverse: https://www.zooniverse.org/

**Priority order when sources conflict:** original archived data and headers/labels → primary laboratory measurement and specimen documentation → official product documentation → verified code and logs → provisional crosswalks → research notes and AI-generated interpretations. Preserve disagreements instead of silently resolving them.

## 3. Research history and accomplished work (not all independently reverified)

### 3.1 Our M³ processing pipeline

Existing project history reports Python scripts/modules with these roles (verify actual names and interfaces in repo):

- `run_preprocessing`: input ingestion, reflectance preparation, filtering.
- `run_feature_extraction`: continuum removal, band centers and spectral features.
- `run_unsupervised_clustering`: Gaussian mixture model (GMM) clustering.
- `qa_plot_band_detection`: band detection diagnostics.
- `make_feature_maps`: spatial feature visualizations.

Science focus: M³ spectral behavior, Fe-bearing absorptions, preliminary FeO estimates, lunar regolith mineralogical interpretation, Apollo 17-oriented mapping, and possible ISRU implications. **A band center, a spectral proxy, and a measured FeO wt% are different quantities.** Do not label estimates as measured ground truth.

Earlier reported software environment: Python 3.11.9, NumPy 2.4.6, SciPy 1.17.1, pandas 3.0.6, Matplotlib 3.11.2, scikit-learn 1.9.1. **These are historical reported versions, not the required environment for the advisor extractor.** Reproduce actual environments in lock files or manifests.

### 3.2 Earlier M³ diagnostic and verification

For an **earlier/different** snapshot `M3G20081118T222604_V01`, a diagnostic reported shape `[1182, 304, 85]`, flagged bands 1–2 as missing/bad in the working analysis, and listed wavelength samples around 750.44 and 950.06 nm. Reported maximum Python/header-VRT wavelength disagreement was ~0.005 nm. This is **metadata consistency evidence**, not a full independent numerical NASAView pixel validation. Do **not** confuse 1,182 lines in this earlier snapshot with **11,935** in the prescribed snapshot.

For `M3G20090107T011405`, previous work downloaded/inspected V01 RFL and V02 LOC/OBS-related products, identified associated labels, and installed NASAView 3.18.0 in an Ubuntu 22.04 VM running through UTM on macOS. NASAView opened products and screenshots were taken, but was slow/unreliable and a later launch failed. **There is no completed, documented pixel-by-pixel numerical NASAView vs Python validation yet.** Do not claim the assignment is finished. A faster native Linux workstation or suitable shared compute environment would help.

### 3.3 RELAB–Atlas crosswalk work

Advisor repository map (inspect actual files before relying on them):

- `M3_RELAB_Atlas_Crosswalk_v1/collect_atlas_index.py` → `atlas_samples.csv`.
- `relab_extract_raw.py` → `relab_raw_native_2026-10-04/`.
- `build_relab_atlas_crosswalk.py` → `crosswalk_output_v2_2026-10-03/`.
- PDF-processing code under `atlas_github_tacc_pipeline/code/`, with `data/parsed/` and `data/structured_v1/`.
- Historical chemistry extraction example: `data/structured_v1/atlas_feo_measurements.csv`.
- Historical preliminary M³ ML table: `data/ml_preliminary_v1/m3_feo_ml_dataset.csv`.
- Historical RELAB/Atlas chemistry table: `relab_raw_native_2026-10-04/atlas_relab_feo_table.csv`.

Our earlier audit (2026-10-08) counted **1,437** RELAB spectral records and **1,437** crosswalk records; **1,129** full 700–1000 nm coverage, **92** partial coverage. Full-coverage crosswalk labels: `subsample_or_fraction` 1,073; `non_apollo` 42; `atlas_missing` 10; `sample_number` 4. All-record labels: `subsample_or_fraction` 1,369; `non_apollo` 46; `atlas_missing` 18; `sample_number` 4. These are **crosswalk/coverage counts, not counts of independently measured FeO-linked spectra**.

In the advisor's **most recent direction**, the number of usable cases where both a spectrum and FeO are known, even via parent-level linkage, is described as **~56**, and a RELAB filter for `chemistry available` + `returned lunar samples` returns **51** values. These are different selection criteria; **do not equate or reconcile them without a reproducible query**. The advisor identifies insufficient spectrum–FeO overlap as the main bottleneck, rather than lack of Atlas FeO measurements.

Atlas compendia can contain multiple FeO measurements for a single parent sample. Previously noted examples: sample `10003` reported 19.8, 19.8, 19.7, and 20.51 wt% FeO across different references/methods; sample `10020` reported values including 16.1, 17.6, 18.0, 18.79, 19.03, 19.14, 19.15, 19.35. **Verify each value, citation, material/fraction, and unit in original PDFs before scientific use.** Different rocks, soils, fractions, clasts, aliquots, analytical methods, and publications must not be naively averaged.

The preliminary ML table reportedly contains direct 750 and 950 nm reflectance fields, ratios, Lucey-style `h_Fe` and FeO estimates, Kumar-style linear/power FeO estimates, and 74 M³ reflectance bands. These are **derived predictors/proxies**, not laboratory-validated FeO labels. Audit spectral band definitions, calibration assumptions, and the actual dataset before training models.

### 3.4 Adams legacy reflectance

Advisor reports **~483 Adams sample identifiers** with additional curves, but modern Atlas ID reconciliation is unresolved. A provisional mapping lives in `data/adams_id_lists/adams_atlas_crosswalk_validated.csv` in the advisor repository. Despite the filename `validated`, do not assume independent literature validation. The mapping and thesis-reported FeO/IS (age/maturity index) require provenance review; thesis-derived values may be model-based rather than direct chemical assays. Find the underlying dissertation, its tables, references, measurement methods, and original Adams sample documentation before accepting these labels. Maintain `legacy_id`, `modern_sample_id`, `mapping_evidence`, `mapping_confidence`, `source_reference`, and `review_status`.

## 4. Advisor's exact stage-1 extraction protocol — mandatory

**Attached reference:** `INSTRUCTIONS_FOR_MAX_M3_EXTRACTION (1).txt`, titled *M3 STAGE-1 EXTRACTION: INSTRUCTIONS FOR MAX*. Keep the original text alongside this master context in `docs/references/` or an equivalent path; the text is the authoritative detailed procedure. The following is a faithful operational summary.

**Test snapshot:** `M3G20090107T011405`
**Expected shape:** **11,935 image lines × 304 detector samples × 85 RFL bands**. Different snapshots may have different line counts. RFL/LOC/OBS should share spatial dimensions for a snapshot.

**Seven input files, original names, same input directory:**

```text
M3G20090107T011405_V01_RFL.IMG
M3G20090107T011405_V01_RFL.HDR
M3G20090107T011405_V01_RFL.IMG.vrt
M3G20090107T011405_V02_LOC.IMG
M3G20090107T011405_V02_LOC.HDR
M3G20090107T011405_V02_OBS.IMG
M3G20090107T011405_V02_OBS.HDR
```

Do not alter source files. For NASAView also obtain original PDS detached labels, typically corresponding `*_L2.LBL` for RFL and `*_L1B.LBL` for ancillary products, plus any referenced dependencies. **NASAView reads original labels/data, never our generated TSV files.**

**Semantics:** RFL is dimensionless L2 reflectance, 85 bands. LOC is longitude east (degrees), latitude (degrees), lunar radius at pixel center (meters). OBS contains ten aligned planes: Sun azimuth, Sun zenith, M³ azimuth, M³ zenith, phase angle (degrees), Sun path offset (AU), M³ path (meters), local slope (degrees), local aspect (degrees), cosine of local incidence (unitless). ENVI `.HDR` defines dtype, byte order, interleave, dimensions, wavelengths, ignore values; `.vrt` is checked for exact complete band mapping but the default memmap path does not read values through VRT.

**Advisor-supplied program:** `M3_stage1_extractor_v2.py`. **Received; preserve unchanged.** Verify its checksum against the recorded baseline before any new run. Advisor's tested environment: Python **3.12.14**, NumPy **2.1.3**, GDAL **3.9.3** optional. NumPy-only `memmap` backend does not need GDAL. Do not silently use our historical Python environment instead.

**Example shell workflow (replace all placeholder paths):**

```bash
conda create -n m3-stage1 -c conda-forge python=3.12 numpy=2.1
conda activate m3-stage1
python --version
python -c 'import numpy; print(numpy.__version__)'

INPUT=/path/to/seven/original/files
CODE=/path/to/M3_stage1_extractor_v2.py
WORK=/path/to/new/empty/work_directory
mkdir -p "$WORK/logs"
sha256sum "$CODE"  # macOS fallback: shasum -a 256 "$CODE"
grep -iE 'samples|lines|bands|data type|interleave|byte order|ignore|wavelength' "$INPUT"/*.HDR
python "$CODE" --input-dir "$INPUT" --output-dir "$WORK/memmap" \
  --backend memmap --bands all --expect-lines 11935 --dry-run \
  > "$WORK/logs/memmap_dry_run.json"
# Examine dry-run JSON; stop if anything is unexpected.
mkdir -p "$WORK/memmap"
time python "$CODE" --input-dir "$INPUT" --output-dir "$WORK/memmap" \
  --backend memmap --bands all --expect-lines 11935 \
  2>&1 | tee "$WORK/logs/memmap_all.log"
conda env export --from-history > "$WORK/environment_requested.yml"
conda list --explicit > "$WORK/environment_explicit.txt"
```

**Output:** 85 RFL band TSVs; three LOC TSVs (lon/lat/radius); ten OBS TSVs; one derived elevation TSV (`radius - 1,737,400 m` for valid pixels) = **99 data tables**; a JSON stage-1 manifest and a TSV data dictionary. Every TSV is **source-native orientation**: 11,935 rows × 304 columns; table `(i,j)` corresponds to source line/sample `(i,j)` with indexing convention documented. Transpose is for **display only**; no silent rotation/transposition/resampling in data extraction.

**Optional independent backends:** `gdal-array` (GDAL `Band.ReadAsArray`, no XYZ intermediate), and `gdal-xyz-legacy` (historical slow XYZ conversion, possible Float64 LOC precision loss). For a bounded legacy test use bands `1,9,19,85`; don't needlessly produce another full set. Other switches include `--hash-inputs`, `--no-elevation`, `--chunk-lines`, `--overwrite`, `--display-orientation`, `--bands 9,19`. Record chosen flags and effects.

**NASAView protocol:** Open original label + archive files; record version, label, exact band/line/sample coordinates and whether indexing is 0-based or 1-based. Compare **numeric values** across corners, center, ordinary pixels, NoData pixels, and early/mid/late bands. Compare RFL first; LOC and OBS where numerical viewing is supported. Note display stretch/scaling, byte swapping, pixel orientation and any automatic transformations. A screenshot or image resemblance is **not** numerical validation. If L2 cannot be opened or numeric values cannot be exposed, document this limitation, rather than invent a pass. Log every discrepancy with both values, absolute/relative differences, coordinates, and settings.

**Return:** commands, version/environment exports, input filenames/sizes/hashes, manifest/data dictionary, runtime/disk metrics, independent NASAView comparisons, errors/warnings, and assessment of dtype, byte order, band order, pixel order, and correctness. Use **the original attached instructions** for details not summarized here.

## 5. Scientific data model — keep identities and evidence distinct

Recommended relational entities (adapt to actual data; don't manufacture measurements):

1. `apollo_parent_sample`: canonical Apollo sample ID, mission, sample class, source.
2. `specimen_or_fraction`: child specimen ID, parent ID, material type (soil, rock, mineral, fraction), preparation, provenance.
3. `spectrum`: spectrum/measurement ID, source (RELAB/Adams), original specimen ID, wavelength units, wavelength vector, reflectance vector, acquisition details, coverage flags, archive URL, checksum.
4. `chemistry_measurement`: measured analyte FeO (wt%), specimen/parent association, analytical technique, laboratory/publication, uncertainty (if supplied), source page, whether direct assay vs calculated proxy.
5. `sample_crosswalk`: from/to IDs, match level (`exact_specimen`, `fraction`, `parent_only`, `provisional`, `unmatched`), rationale, evidence URL/page, reviewer, confidence, review status.
6. `derived_spectral_features`: input spectrum ID, continuum removal parameters, 750/950 nm features, band centers/depths, algorithm version, missingness.
7. `m3_pixel`: product ID, row, column, lon/lat, spectral array, geometry, quality flags, provenance; **not** an Apollo ground-truth specimen.

**No leakage:** When splitting data for model validation, group by parent sample (and possibly acquisition/related specimen), not randomly by individual spectra from the same parent. Avoid pseudo-replication. Explicitly report whether FeO is `measured_exact_specimen`, `measured_fraction`, `measured_parent_proxy`, `literature_derived`, `model_estimated`, or `missing`. Never train a measured-label regression on a mixture of proxy types without stratifying/justifying.

**Averaging rule:** Do not average all FeO values for a parent without checking that they describe the same physical material and comparable analytical methods. Preserve individual rows and citations; compute any aggregate only with a documented inclusion rule and uncertainty/sensitivity analysis.

**Coverage rule:** Check monotonic wavelengths, wavelength units (nm vs µm), gap size, interpolation behavior, instrument bandpass, reflectance conventions, and whether a given curve actually covers 700–1000 nm. Do not silently extrapolate.

## 6. Historical proposed architecture and future enhancements

**Historical design sketch, not the current file layout.** The active package is `src/lunar_m3`; see `docs/architecture.md`. Keep the research core separate from any future interface:

```text
m3-regolith/
  README.md
  AGENTS.md                         # concise operational instructions for coding agents
  docs/
    M3_CODEX_MASTER_CONTEXT.md     # this document
    references/                     # advisor instructions, only if redistribution permitted
    methods.md
    provenance.md
    validation_protocol.md
    decisions.md
  src/m3_regolith/
    io/                              # ENVI/PDS parsing, memmap, VRT checks
    qa/                              # file/layout checks, masks, diagnostics
    spectra/                         # continuum, band features
    crosswalk/                       # RELAB, Atlas, Adams joins
    models/                          # exploratory FeO estimation, clearly labeled
    visualization/                   # plots and quicklooks
  apps/
    streamlit_app.py                 # optional local/hosted explorer
  tests/
    fixtures/                        # small synthetic ENVI files
    test_endianness.py
    test_interleave.py
    test_orientation.py
    test_nodata.py
    test_wavelengths.py
    test_crosswalk.py
  scripts/
  outputs/                           # generated, gitignored
```

**Do not reorganize an existing repository blindly.** Inspect it, propose small migrations, preserve old commands until tests pass.

Engineering acceptance criteria:

- Support BSQ/BIL/BIP interleave, byte order, data type, header offset, variable dimensions, NoData and bad-band masks from headers.
- Validate file sizes and header/VRT agreement; fail loudly on unexpected layouts.
- Preserve source-native coordinates; make display transpose explicit and testable.
- Support windowed reads / selected bands / spatial regions, rather than materializing whole cubes.
- Offer compact formats (e.g., NumPy arrays, Zarr or chunked Parquet where appropriate) and export selected TSVs; **do not default to 99 huge text files for interactive use**.
- Write reproducible manifest with input hashes when feasible, git commit, package versions, processing flags, warnings, quality checks, and timings.
- Include synthetic fixture tests for each binary layout and at least one documented independent real-data pixel benchmark.
- Do not implement hidden photometric correction, continuum removal, interpolation, or FeO calibration inside a function called `extract`.
- Any speedup must preserve numeric correctness; benchmark memory/disk/throughput on bounded regions.

**GUI choice:** For immediate progress, use **Streamlit** (local Python application) for drag/select product, metadata inspector, single-band quicklook, spectrum-at-pixel, wavelength list, NoData overlay, coordinate readout, and export selected pixel/band/ROI. For a shareable polished static front end, GitHub Pages can host documentation or a client-side demo with **small precomputed data**, but **GitHub Pages cannot execute a Python server or process giant M³ cubes**. A production React/Next.js frontend requires a separate backend/compute/storage service for heavy datasets. Do not upload raw multi-GB PDS products to the web repo or publicly hosted demo by default. A browser viewer should display tiles/previews and request bounded spectra/ROIs from a backend. Prioritize trustworthy science over visual polish.

## 7. Zooniverse — practical experiment design

Citizen scientists cannot reliably infer quantitative FeO wt% from a plotted curve without validated calibration and labels. Instead pilot tasks that are **visual, bounded, and objectively assessable**:

**Workflow A — Spectral feature annotation (best first pilot):** Show a standardized reflectance curve with wavelengths/units and optional continuum-removed view; ask whether a ~1 µm absorption is clearly present, ambiguous, absent, or unusable/noisy. Optional mark approximate minimum region. Compare consensus to expert annotations and algorithm output. Do not call absorption alone a measured FeO concentration.

**Workflow B — Atlas evidence extraction:** Show a short permitted compendium excerpt/table; ask volunteers to transcribe FeO value, unit, measurement method, sample/fraction ID, and page. Use multiple independent classifications plus expert adjudication. Respect source licensing/attribution.

**Workflow C — Sample-ID match triage:** Show two sample labels and provenance snippets; ask whether they refer to the exact same specimen, a parent–fraction relationship, different samples, or uncertain. Use only curated, sufficiently clear cases; expert verification is essential.

**Workflow D — Spectrum QA:** Flag artifacts, missing segments, abnormal noise, or poor 700–1000 nm coverage; compare volunteer consensus with automated quality flags.

**Pilot:** Define 30–100 curated subjects with gold-standard expert labels; test clarity, task duration, volunteer agreement, ambiguous cases, consensus thresholds, export format, and downstream scientific utility. Separate training/tutorial subjects from validation subjects. Write accessible instructions, examples, caveats, privacy/licensing statement, and a data-management plan. Use a draft/private Zooniverse project; invite collaborators via official role features. Confirm platform limitations in current documentation before promising specific offline functionality.

## 8. Immediate priorities and definition of done

### P0 — Set up reproducible Codex workspace

- Clone/read our repository and inspect `git status`, README, entry points, dependencies, tests, current issues.
- Keep the advisor ATLAS repository **separate** and read-only initially; do not mix its generated data with our source code without provenance.
- Add this master document and the original extraction instructions; add `AGENTS.md` with a short task charter.
- Record which required original M³ files and PDS labels are available locally; never assume the files are present.
- Establish gitignore for raw images, virtual environments, credentials, generated TSVs, large arrays, and screenshots with private paths.

### P1 — Independent extractor verification

- Maintain our synthetic ENVI regression tests and coordinate/value comparison scripts.
- For new comparisons: hash/run the received advisor program **unchanged** and preserve new outputs separately.
- Compare advisor memmap ↔ optional GDAL array ↔ our extractor for identical band/line/sample points; then compare independently to original NASAView where supported.
- Publish a clear **pass/fail/inconclusive** matrix; attach discrepancies and reproducible logs. Never claim completion on screenshot evidence.

### P2 — RELAB/Atlas/Adams data audit

- Reproduce the 1,437/1,129/92 counts from exact files and define denominators.
- Review the current pinned ATLAS release (the ~56 count is historical) with inclusion criteria; quantify `exact_specimen`, `fraction`, `parent_proxy`, `uncertain`, and `missing` cases.
- Audit a small random and high-impact sample of compendium FeO records against PDF pages.
- Review Adams mapping and source dissertation; generate a review queue, not a falsely certain join.

### P3 — Zooniverse proof of concept (parallel, start immediately)

- Draft the spectral-feature workflow and 30-subject pilot dataset; add an expert answer key.
- Verify current project builder, collaboration, subject upload, and draft/private testing options.
- Produce tutorial copy and one offline/mock workflow, then request advisor review before launch.

### P4 — GUI / public showcase

- Build local Streamlit viewer **after** core reader has fixture tests and safe bounded reads.
- Add product metadata, single-band image, pixel spectrum, selected ROI, and export.
- Publish GitHub Pages docs with screenshots/small demo data; host actual processing only on a suitable Python-capable backend if necessary.

## 9. What to provide Codex and what NOT to provide

Provide:

1. Our repo (working tree, branches, README, requirements/environment, scripts, tests).
2. This Markdown file plus original `INSTRUCTIONS_FOR_MAX_M3_EXTRACTION (1).txt`.
3. The advisor's `.py` unmodified and with checksum.
4. A local path to the **seven original** M³ files and original NASAView PDS `.LBL` files; do not upload giant products unless environment supports them.
5. Relevant advisor ATLAS repository **as reference**, specific crosswalk CSVs and selected PDF/source files, with clear licensing and provenance.
6. NASAView screenshots/logs **as supporting evidence**, not proof of numerical equivalence.
7. A list of computing constraints: Mac/UTM Ubuntu, available RAM/SSD, whether TACC/Linux workstation is available, and whether GUI should be local or hosted.
8. Advisor feedback and the precise requested deliverable/date.

Do not provide secrets, tokens, credentials, personal account logins, proprietary unpublished data without permission, or bulk binary datasets to a public web deployment. Do not modify original source data or the advisor's extractor during baseline verification.

## 10. Coding-agent rules / guardrails

1. **Read before writing:** inspect code, metadata, tests, and original documentation first.
2. **Report evidence:** every scientific claim needs a file, line, query, numerical comparison, or primary citation.
3. **Do not fabricate:** never invent measured FeO values, matches, NASAView observations, successful tests, or advisor instructions.
4. **Preserve independence:** our extractor and the advisor's extractor must be run as separate implementations; avoid copying their logic before comparison.
5. **Small changes:** propose a plan, edit minimal files, run focused tests, summarize changes and remaining uncertainty.
6. **Reproducibility:** preserve raw inputs, hashes, versioned outputs, environment, exact CLI commands, and failed attempts.
7. **No silent transformations:** document masking, calibration, wavelength resampling, display orientation, interpolation, and aggregation.
8. **Human approval:** no destructive data operations, credential use, public Zooniverse launch, or deployment of large datasets without explicit approval.
9. **Separate states:** `confirmed_by_source`, `reproduced_locally`, `historically_reported`, `hypothesis`, `blocked`, `planned`.
10. **Scientific caution:** laboratory spectrum–chemistry joins are not automatically orbital ground truth; state material/spatial/spectral mismatch and uncertainty.

## 11. First Codex instruction — paste as the opening task

> Read `docs/M3_CODEX_MASTER_CONTEXT.md` and the original advisor extraction instructions fully. Inspect this repository and report (a) what exists, (b) what is missing, (c) what has tests, and (d) what is only historically reported. Do not write code yet. Then propose a prioritized, smallest-first implementation plan for independent M³ reader validation, the FeO crosswalk audit, a Zooniverse pilot, and a local Streamlit viewer. Keep the advisor's received `M3_stage1_extractor_v2.py` unmodified. Clearly mark blockers and ask only for essential missing files/paths. After I approve the plan, implement one small verified task at a time with tests and concise change logs.

## 12. Known unresolved questions

- Does a new run use the recorded unchanged advisor checksum and a separate output directory?
- Are all seven snapshot files plus original L1B/L2 labels currently accessible in the Codex environment?
- Can NASAView numerically expose the required L2 reflectance pixels for this product, or only display them?
- Do new input files match the recorded headers, hashes and types (Float32 RFL/OBS, Float64 LOC; BIL little-endian)?
- Which current ATLAS release and exact-specimen versus parent-associated chemistry policy should define the joint dataset?
- Which Adams IDs have independent literature-backed modern mappings, and which FeO values are actual chemical assays?
- What Zooniverse account/project permissions and source reuse rights have collaborators approved?
- What are available workstation/TACC resources and disk limits?

**Success standard:** A reproducible, independently checked extraction pipeline; a provenance-aware FeO/spectrum dataset with honest uncertainty; a validated small citizen-science pilot; and a user-friendly viewer that never obscures the underlying science.
