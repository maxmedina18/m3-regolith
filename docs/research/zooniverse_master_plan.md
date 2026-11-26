# PROJECT: M³ — MAPPING MOON IRON
## Automated Apollo–RELAB Spectral Analysis, Citizen Science and Lunar Mapping Infrastructure

---

## 1. ROLE AND OPERATING PRINCIPLES

Act as a senior scientific software engineer, computational planetary scientist, data engineer and research collaborator.

You are extending an existing undergraduate research project involving Chandrayaan-1 Moon Mineralogy Mapper (M³) hyperspectral observations, Apollo lunar samples, RELAB laboratory spectra, Lucey iron-abundance estimation and Zooniverse citizen science.

Prioritize:

- Scientific correctness.
- Reproducibility.
- Automation.
- Data provenance.
- Maintainable software architecture.
- Numerical accuracy.
- Explicit uncertainty and limitations.
- Scalability from hundreds to thousands of spectra and eventually billions of orbital pixels.

Inspect existing infrastructure before implementing anything.

Do not unnecessarily rebuild completed work. Do not silently modify scientific equations, source datasets, calibration constants or previously documented research results.

Distinguish scientific validation from successful software execution.

---

## 2. EXISTING REPOSITORY

GitHub repository:

https://github.com/maxmedina18/m3-regolith

Local repository:

`/Users/max/Developer/m3-regolith`

The local repository may contain newer scripts, datasets and research results than GitHub.

Begin by inspecting:

- Current Git status and working tree.
- Existing Python modules.
- Existing scientific documentation.
- Research scripts.
- Data inventories.
- Generated research outputs.
- Existing tests.
- Untracked local research artifacts.

Preserve existing user modifications.

Do not overwrite historical results or advisor-provided datasets.

Keep all new development inside the existing repository. Do not create an unrelated standalone project.

---

## 3. PRIMARY RESEARCH OBJECTIVE

Develop an automated pipeline that:

1. Identifies eligible lunar RELAB spectral measurements.
2. Retrieves their numerical reflectance data and metadata.
3. Applies our previously implemented Lucey et al. (1995) methodology.
4. Associates spectra with available Apollo chemical measurements and collection provenance.
5. Generates standardized reflectance PNG graphs.
6. Prepares Zooniverse-compatible subject manifests.
7. Supports uploading approximately 1,000 subjects initially.
8. Scales toward 10,000 unique subjects as eligible datasets become available.
9. Retrieves completed citizen-scientist classifications.
10. Aggregates classifications into high, intermediate, low, uncertain and poor-quality buckets.
11. Compares volunteer classifications against Lucey predictions and appropriate chemical reference data.
12. Establishes a foundation for later application to geolocated M³ orbital spectra and global lunar iron mapping.

The long-term objective is an interactive web-based lunar FeO abundance atlas.

The immediate objective is a functioning, reproducible RELAB-to-Zooniverse pipeline.

---

## 4. MANDATORY EXISTING RESEARCH CONTEXT

The primary inventory is located at:

`results/apollo_inventory/2026-11-23/`

Inspect:

- `review_queue.html`
- `spectrum_inventory.csv`
- `apollo_parent_inventory.csv`
- `README.md`

The review queue is available locally at:

`file:///Users/max/Developer/m3-regolith/results/apollo_inventory/2026-11-23/review_queue.html`

Also inspect:

- `results/lucey1995/2026-11-23/`
- `results/lucey1995/2026-11-23_reviewed/`
- `results/lucey1995/2026-11-23/analysis_source.py`
- `scripts/apollo/fetch_lucey_subset.py`
- `scripts/apollo/test_lucey1995.py`
- `data/reference/atlas_2026-11-23/lucey_subset/manifest.json`

Locate the research report titled:

"From Apollo sample records to a first Lucey diagnostic"

Dated November 23, 2026.

Locate the existing 30-spectrum Zooniverse usability pilot, which the report identifies as unuploaded.

Reuse any appropriate existing subject-generation, metadata and graph-rendering infrastructure.

These artifacts are the methodological source of truth for this implementation.

If a required file cannot be located, report that explicitly. Do not fabricate its contents.

---

## 5. PREVIOUS INVENTORY RESULTS

Our previous research established:

| Dataset | Count |
|---|---:|
| ATLAS records | 2,697 |
| Associated RELAB measurements | 1,437 |
| Associated Apollo parents | 124 |
| Spectra with wavelength extrema bracketing 750–950 nm | 1,130 |
| FeO-labelled spectra | 523 |
| Parents associated with FeO-labelled spectra | 107 |
| Upstream direct-association spectra | 105 |
| Direct-association parents | 33 |
| Unconsolidated-mixture candidates | 35 |
| Screened spectra after chemistry discrepancy exclusions | 13 |
| Screened parent identities | 10 |

These counts represent different levels of scientific eligibility.

Do not treat all 1,437 measurements as independent chemically validated specimens.

Reproduce or verify these counts against the existing inventory.

Recorded wavelength extrema do not guarantee valid exact measurements at 750 and 950 nm.

The initial target is up to 1,000 eligible graphs. If fewer qualify, report the actual number and explain why.

Never duplicate measurements merely to reach a numerical target.

---

## 6. DATA SOURCES AND PROVENANCE

Public NASA RELAB Spectral Library:

https://pds-speclib.rsl.wustl.edu/

Direct PDS archive:

https://pds-geosciences.wustl.edu/speclib/urn-nasa-pds-relab/

Example measurement:

https://pds-speclib.rsl.wustl.edu/measurement.aspx?lid=urn:nasa:pds:relab:data_reflectance:c2ls34

Our existing inventory uses the pinned ATLAS commit:

`b1d6f395339595af23064746ac6c86f3a5c1ad16`

Preserve this pinned data source.

Use the existing inventory as the discovery catalog.

Do not manually scrape screenshots or require the researcher to download graphs individually.

Automatically retrieve missing native spectral files using the established ATLAS retrieval methodology.

Preserve:

- Source URLs.
- Original filenames.
- Measurement IDs.
- Specimen IDs.
- Git blob hashes.
- SHA-256 checksums.
- Download timestamps.
- Source commit.
- Parser version.
- Data lineage.

If independently downloading files from NASA PDS, retain them as separately documented sources and compare their contents against the pinned ATLAS copies.

Do not silently substitute one source for another.

Implement caching and resumable downloads.

---

## 7. EXACT LUCEY ET AL. (1995) METHODOLOGY

This requirement is critical.

Use the original equation implemented in our November 23 diagnostic.

Do not use the older provisional September FeO calibration in the repository.

Reference:

Lucey, Taylor and Malaret (1995).

Abundance and Distribution of Iron on the Moon.

Science 268, 1150–1153.

DOI: 10.1126/science.268.5214.1150

The exact previously implemented equation is:

```python
x = R750
y = R950 / R750

theta = -np.arctan((y - 1.26) / (x - 0.01))

fe_wt_pct = 17.83 * theta - 6.82
```

The origin is:

```python
origin = (0.01, 1.26)
```

Theta is measured in radians.

Mandatory requirements:

- Use absolute native reflectance.
- Require finite, nonnegative reflectance values.
- Require R750 > 0.01.
- Use the original arctangent expression.
- Do not substitute atan2.
- Do not wrap angles.
- Do not normalize reflectance.
- Do not apply continuum removal before this calculation.
- Do not refit coefficients.
- Do not modify the origin.
- Do not clip negative predictions.
- Do not silently discard physically implausible predictions.
- Record unsupported inputs and failure reasons.

Preserve the exact conditional FeO-equivalent conversion from the previous report:

```python
FE_MASS_FRACTION_IN_FEO = 55.845 / (55.845 + 15.999)

feo_equivalent_wt_pct = (
    fe_wt_pct / FE_MASS_FRACTION_IN_FEO
)
```

The equation predicts elemental Fe, not directly measured FeO.

Store elemental Fe and conditional FeO-equivalent predictions separately.

The conversion assumes that reference chemistry reports total iron expressed as FeO equivalent.

This chemical reporting basis remains unresolved.

Every comparison must disclose this assumption.

Do not present calculated FeO-equivalent values as independently measured chemical abundances.

The full original paper and calibration conditions still require scientific review. Arithmetic reproduction alone does not establish complete methodological validation.

---

## 8. NATIVE SPECTRAL PARSING

Reuse our existing XML-aware parser.

The previous implementation parses:

- XML-defined byte offsets.
- Fixed record lengths.
- Field positions.
- Explicit wavelength units.
- Native wavelength and reflectance values.

Require:

- Finite wavelengths.
- Strictly increasing wavelengths.
- Explicit units.
- Valid reflectance data.
- Unique measurement identifiers.
- Consistent metadata associations.

For the primary diagnostic, require exact native measurements at 750 and 950 nm.

Do not introduce interpolation into the primary diagnostic.

If interpolation is necessary to expand coverage, implement a separate experimental mode requiring explicit activation.

Record:

- Interpolation method.
- Bracketing wavelengths.
- Wavelength gaps.
- Interpolated values.
- Applicable limitations.

Do not mix interpolated results with exact-native results without clearly identifying them.

Preserve the complete numerical spectra for subsequent research.

---

## 9. SAMPLE IDENTITY AND METADATA

For every measurement, retain all available:

- Internal subject ID.
- RELAB measurement ID.
- RELAB specimen ID.
- Apollo parent sample number.
- Exact subsample designation.
- Apollo mission.
- Collection location.
- Documented geographic coordinates.
- Coordinate source and precision.
- Material type.
- Material description.
- Grain fraction.
- Specimen preparation.
- Measurement date.
- Incidence angle.
- Emission angle.
- Phase angle.
- Native wavelength coverage.
- Chemistry source.
- Chemistry association scope.
- Upstream FeO claim.
- Upstream Is/FeO maturity claim.
- Review status.
- Exclusion reasons.
- Original measurement webpage.
- Source data file references.

Preserve the distinction between:

1. Apollo parent sample.
2. Physical specimen or subsample.
3. Grain or mineral fraction.
4. Individual spectral measurement.
5. Chemical assay.

Multiple spectra associated with one Apollo parent are not independent lunar compositions.

Never invent geographic coordinates.

Never substitute an Apollo landing-site coordinate for an exact specimen collection location without explicitly identifying the approximation.

Distinguish:

- Exact documented collection coordinates.
- Approximate collection coordinates.
- Mission-level collection provenance.
- Unknown coordinates.

Prioritize subjects with documented collection provenance.

---

## 10. PRESERVE PREVIOUS SCIENTIFIC EXCLUSIONS

The November 23 review identified two unresolved chemistry discrepancies:

1. Measurement `cqls65`, associated with Apollo 61221,115, while the chemistry notes describe Apollo 12 mare basalt 12065.

2. Twenty-one spectra associated with 62231,14, while the corresponding chemistry notes describe Apollo 16 soil 62230.

These 22 measurements were excluded from the screened diagnostic.

Do not silently correct, reinstate or reinterpret these associations.

They may be retained in a separately identified review or unlabelled dataset, but must not serve as verified chemistry reference subjects.

Preserve the previous unconsolidated-mixture selection rule.

Preserve the primary common measurement geometry:

- Incidence: 30 degrees.
- Emission: 0 degrees.
- Phase: 30 degrees.

Clearly distinguish soil-like unconsolidated mixtures from rocks, chips, minerals, mineral separates and other preparations.

The Lucey relationship must not automatically be assumed equally applicable to all material types.

---

## 11. DATASET TIERS

Create explicit scientific eligibility tiers.

### Tier A — Screened reference candidates

Previously screened:

- 13 spectra.
- 10 Apollo parents.

These are provisional reference candidates.

They have undergone a metadata discrepancy screen, but chemical reporting basis, fraction comparability and original-publication verification remain unresolved.

### Tier B — Direct-association review candidates

Previously established:

- 105 spectra.
- 33 Apollo parents.

Preserve all upstream chemistry claims and review flags.

Prioritize unconsolidated mixtures with comparable measurement geometry.

### Tier C — Expanded RELAB subjects

Select eligible measurements from the broader 1,437-spectrum inventory.

Target up to 1,000 unique eligible graphs.

Spectra without verified chemistry can be used for exploratory classification or usability testing, but cannot serve as independently chemically labelled validation examples.

### Tier D — Future orbital M³ subjects

Geolocated M³ orbital spectra extracted from RFL, LOC and OBS products.

These will support actual lunar surface mapping.

Do not conflate laboratory specimens with orbital pixels.

Do not include Tier D in the immediate implementation unless needed for interface planning or existing software tests.

---

## 12. AUTOMATED GRAPH GENERATION

The user-facing deliverable is a collection of real lunar spectral graphs resembling the existing NASA RELAB graph interface.

The current Zooniverse prototype already displays one manually downloaded RELAB PNG successfully.

We want that exact volunteer experience, but scaled to 1,000–10,000 graphs.

Automatically render graphs from the underlying numerical spectral measurements using Matplotlib or existing repository visualization utilities.

Graph requirements:

- White background.
- Clean blue spectral curve.
- Horizontal axis: Wavelength (nm).
- Vertical axis: Reflectance.
- Readable tick labels.
- Subtle gridlines.
- Consistent image dimensions.
- Consistent wavelength ranges within comparable subject sets.
- Consistent absolute reflectance scales wherever scientifically appropriate.
- No misleading normalization.
- No misleading smoothing.
- No clipping of valid measurements.
- Clearly identifiable 750 nm and 950 nm reference positions.
- Professional scientific appearance.
- Suitable PNG image size for Zooniverse.

Use a reusable graph template.

Generate the actual spectra, not fabricated or illustrative curves.

Create two render modes where appropriate:

### Volunteer-facing mode

Display only the information necessary for classification.

Do not reveal:

- Calculated FeO-equivalent abundance.
- Reference chemistry.
- Expected answer.
- Predicted bucket.
- Colour coding that reveals the classification.

Use opaque subject identifiers.

### Research-facing mode

Include:

- Measurement ID.
- Specimen identity.
- Collection provenance.
- R750.
- R950.
- Reflectance ratio.
- Lucey prediction.
- Available chemical reference values.
- Geometry.
- Review flags.

Keep research-facing graphs separate from volunteer uploads.

---

## 13. LUCEY PLANE VISUALIZATION

Generate a research-facing diagnostic plot of the original Lucey plane:

- Horizontal axis: R750.
- Vertical axis: R950/R750.
- Origin: (0.01, 1.26).
- Rays corresponding to explicitly configured abundance categories.
- Points associated with eligible measurements.
- Colours representing chemistry provenance or provisional abundance categories.

Preserve the proposed distinction between composition-related angle and maturity-related movement.

Do not interpret radial distance as independently calibrated maturity.

Consider a separate future usability experiment comparing full-spectrum classification with Lucey-plane classification.

Do not treat volunteer reproduction of a deterministic graphical rule as independent chemical validation.

---

## 14. EXISTING ZOONIVERSE INFRASTRUCTURE

Project name:

Mapping Moon Iron

Project ID:

`35904`

Workflow ID:

`33410`

Workflow name:

Lunar FeO Spectral Classification

Existing workflow question:

"Based on the reference spectra provided, which iron oxide (FeO) abundance category best matches the displayed lunar spectrum?"

Existing five classification choices:

1. High FeO candidate.
2. Intermediate FeO candidate.
3. Low FeO candidate.
4. Unable to determine.
5. Poor-quality spectrum.

The intended interface already exists and has been successfully demonstrated with one manually uploaded RELAB graph.

Preserve this volunteer-facing experience:

- One graph displayed at a time.
- Five classification choices.
- Single-answer selection.
- Help Text.
- Tutorial.
- Field Guide.
- Done button.
- Automatic presentation of the next available subject.

Do not build a replacement classification website.

Do not redesign the existing Zooniverse interface unnecessarily.

The purpose of this implementation is to automate the infrastructure behind the existing interface.

---

## 15. PROFESSOR'S BUCKET SYSTEM

The professor proposed an initial pool of spectral graphs that citizen scientists sort into high and low FeO categories.

Implement an extended version using the five existing buckets:

```text
classified/
├── high_feo/
├── intermediate_feo/
├── low_feo/
├── uncertain/
└── poor_quality/
```

Maintain three independent classification systems:

1. Chemistry-based reference category.
2. Lucey-predicted category.
3. Citizen-scientist consensus category.

Never overwrite one classification with another.

Require explicitly configured researcher-supplied abundance thresholds before assigning high, intermediate and low concentration categories.

Do not invent scientifically validated thresholds.

Use separate threshold definitions for elemental Fe and FeO-equivalent abundance where applicable.

If thresholds have not been approved, generate the graphs and continuous predictions while leaving concentration categories pending.

The research objective is to evaluate whether citizen scientists can distinguish meaningful spectral characteristics and whether their classifications provide useful information beyond the existing deterministic calculation.

Do not assume that volunteer consensus represents measured FeO concentration.

---

## 16. ZOONIVERSE MANIFEST GENERATION

Automatically generate a Zooniverse-compatible manifest associating every PNG with a unique internal subject identifier.

Maintain a separate private research index.

The upload manifest must not disclose predicted categories or chemical answer labels.

The private index should retain:

- Internal subject ID.
- PNG filename.
- RELAB measurement ID.
- RELAB specimen ID.
- Apollo parent.
- Collection provenance.
- Geographic coordinates where documented.
- Coordinate evidence scope.
- Spectral data reference.
- Lucey prediction.
- Reference chemistry.
- Chemistry review status.
- Expected category where appropriate.
- Source checksums.
- Processing version.
- Zooniverse subject ID after upload.

Validate that:

- Every manifest image exists.
- Every subject ID is unique.
- Every image corresponds to real numerical data.
- No duplicate measurements are inadvertently included.
- No answer information leaks into volunteer-facing metadata.
- Images meet current Zooniverse upload requirements.

Generate a manifest suitable for manual bulk uploading through Project Builder and an API-compatible representation for automated uploads.

---

## 17. PROPOSED OUTPUT STRUCTURE

Follow the repository's existing organizational conventions where possible.

Use a new dated output directory.

```text
results/
└── zooniverse/
    └── relab_batch_001/
        ├── README.md
        ├── upload/
        │   ├── spectrum_000001.png
        │   ├── spectrum_000002.png
        │   ├── ...
        │   └── manifest.csv
        ├── reference_examples/
        │   ├── high/
        │   ├── intermediate/
        │   └── low/
        ├── research_only/
        │   ├── subject_index.csv
        │   ├── native_spectra.csv
        │   ├── lucey_predictions.csv
        │   ├── chemistry_associations.csv
        │   ├── private_answer_key.csv
        │   ├── exclusions.csv
        │   └── lucey_plane.png
        ├── exports/
        ├── classified/
        │   ├── high_feo/
        │   ├── intermediate_feo/
        │   ├── low_feo/
        │   ├── uncertain/
        │   └── poor_quality/
        └── provenance/
            ├── manifest.json
            ├── checksums.sha256
            └── batch_report.json
```

Preserve original graphs immutably.

Represent bucket membership using metadata, derived folders, copies or links rather than destructively moving original files.

Exclude bulk downloaded datasets, generated graphs, credentials and private answer keys from Git tracking as appropriate.

Track scripts, tests, documentation and reproducibility configurations in GitHub.

---

## 18. AUTOMATED ZOONIVERSE UPLOADS

Implement an optional uploader using the official Panoptes Python client.

Documentation:

https://panoptes-python-client.readthedocs.io/en/latest/

Project Builder:

https://www.zooniverse.org/lab/35904

Requirements:

- Dry-run mode.
- Manifest validation.
- Image validation.
- Configurable batch sizes.
- Progress reporting.
- Retry handling.
- Rate-limit handling.
- Resumable uploads.
- Duplicate prevention.
- Persistent upload ledger.
- Zooniverse subject ID tracking.
- Subject-set creation or reuse.
- Secure credential handling.

Never commit credentials.

Use environment variables or another appropriate secure local authentication mechanism.

Do not ask the researcher to hard-code passwords into Python scripts.

Verify current Zooniverse subject quotas, media limits and API requirements.

The architecture should support 10,000 or more subjects without redesign, subject to platform capacity and project permissions.

For the initial pilot, manual bulk upload must remain available.

Do not publish the project, change workflow visibility or perform live uploads without explicit authorization.

---

## 19. CITIZEN SCIENCE HELP TEXT

Prepare the following corrected Help Text for the existing workflow.

The original prototype incorrectly described laboratory spectra as direct M³ orbital observations.

Use:

"Each graph represents a reflectance spectrum of lunar material measured across different wavelengths of light. The initial dataset consists of laboratory measurements of returned lunar specimens from the NASA RELAB Spectral Library.

Your task is to compare the displayed spectrum with the reference examples provided in our Field Guide.

Pay attention to:

- The overall shape of the spectral curve.
- Reflectance at 750 nm and 950 nm.
- The location and depth of absorption features.
- Any unusual noise or irregularities.

Select the category that most closely matches the reference examples. If you are uncertain, please select 'Unable to determine' rather than guessing.

Your classifications will help our research team evaluate spectral methods for estimating lunar iron abundance and support the eventual development of a global iron oxide map using Moon Mineralogy Mapper (M³) observations."

Generate an appropriate tutorial and Field Guide draft.

Only use scientifically appropriate reference examples.

Do not label provisional chemistry associations as verified ground truth.

Keep training and evaluation subjects separated by Apollo parent identity.

Do not enable a public abundance-classification experiment until the reference criteria and tutorial have been reviewed.

---

## 20. CLASSIFICATION RETRIEVAL

Zooniverse stores individual volunteer classifications in its database.

Implement support for importing:

- Classification exports.
- Subject exports.
- Workflow exports.

Support manual CSV downloads initially and optional programmatic retrieval afterward.

Official documentation:

https://help.zooniverse.org/next-steps/data-exports/

The classification processing module must:

- Parse annotation JSON.
- Filter by workflow ID.
- Filter by workflow version.
- Associate Zooniverse subject IDs with internal identifiers.
- Exclude development classifications where identifiable.
- Deduplicate repeated records appropriately.
- Preserve individual responses.
- Handle malformed records.
- Handle incomplete classifications.
- Preserve timestamps.
- Record vote counts.
- Calculate agreement.
- Assign provisional consensus categories.
- Retain ambiguous and insufficiently classified subjects.

Make the minimum number of votes and consensus threshold configurable.

Do not interpret volunteer agreement as calibrated scientific confidence.

Generate:

```text
individual_classifications.csv
consensus_results.csv
classification_summary.json
unresolved_subjects.csv
```

Automatically generate the professor's five classified buckets from the consensus results.

Ensure that new classification exports can be processed repeatedly without duplicating records.

---

## 21. SCIENTIFIC EVALUATION

The experiment should evaluate:

- Individual volunteer performance.
- Inter-volunteer agreement.
- Consensus classification performance.
- Agreement with Lucey-predicted categories.
- Agreement with appropriate chemistry reference categories.
- Balanced accuracy.
- Per-class precision and recall.
- Confusion matrices.
- Uncertain classification frequency.
- Poor-quality spectrum frequency.
- Material-type effects.
- Measurement-geometry effects.
- Potential systematic bias.
- Performance grouped by Apollo parent.

Do not use repeated measurements of the same parent as independent validation examples.

Use parent-grouped data partitions for future model development and evaluation.

Keep reference examples separate from blind evaluation subjects.

Preserve the previously established equal-parent-weight median numerical methodology.

Our screened November 23 diagnostic reported:

- Parent count: 10.
- Conditional MAE: 3.014 FeO-equivalent percentage points.
- Conditional RMSE: 3.311 percentage points.
- Conditional bias: +3.014 percentage points.

These results are preliminary conditional diagnostics, not independent validation.

Do not refit the original equation merely to improve these metrics.

Do not claim that citizen-scientist classifications improve abundance accuracy unless demonstrated against appropriate independent reference data.

---

## 22. FUTURE LUNAR MAPPING INTEGRATION

The long-term objective is to generate an interactive map of lunar iron oxide abundance and identify high-concentration regions.

Maintain a clear distinction between two research stages.

### Stage A — RELAB laboratory research

Used for:

- Chemical reference linkage.
- Spectral feature analysis.
- Lucey diagnostic reproduction.
- Citizen science usability testing.
- Volunteer classification evaluation.
- Future model calibration.

### Stage B — Orbital M³ mapping

Used for:

- Actual geographically referenced lunar reflectance measurements.
- Pixel-level abundance estimation.
- Surface-wide classification.
- Uncertainty mapping.
- Quality masking.
- Hotspot detection.

Reuse existing M³ infrastructure:

- RFL reflectance data.
- LOC latitude, longitude and radius.
- OBS observation geometry.

Preserve the unresolved V01 RFL versus V02/V03 ancillary-product alignment issue documented in the repository.

Do not interpret successful binary extraction as proof of geographic alignment or calibrated chemical accuracy.

Before orbital transfer, evaluate:

- Instrument spectral response.
- Reflectance calibration.
- Observation geometry.
- Photometric conventions.
- Optical maturity.
- Spatial mixing.
- Material applicability.
- Chemical reporting basis.
- Generalization beyond Apollo sample locations.

Do not interpolate sparse laboratory specimen classifications into a global lunar abundance map.

---

## 23. FUTURE WEB-BASED ATLAS ARCHITECTURE

Design current outputs to remain compatible with future geographic mapping.

Proposed technology stack:

- Python.
- NumPy.
- Pandas.
- SciPy.
- GDAL.
- Rasterio.
- PyProj.
- Xarray/Zarr where appropriate.
- Cartopy.
- QGIS.
- OpenLayers.
- FastAPI.
- Cloud Optimized GeoTIFF.
- GeoPackage or equivalent vector formats.

Future architecture:

```text
M3 orbital observations
        |
Spectral extraction and preprocessing
        |
Calibrated abundance prediction
        |
Geolocation and reprojection
        |
Lunar raster mosaicking
        |
Quality and uncertainty assessment
        |
Hotspot detection
        |
Cloud Optimized GeoTIFFs
        |
Web-based interactive lunar atlas
```

The final atlas should eventually support:

- Lunar latitude and longitude inspection.
- Estimated FeO-equivalent abundance.
- Original spectral curves.
- Candidate classification layers.
- Prediction uncertainty.
- Observation coverage.
- Source observation IDs.
- Quality-control flags.
- Apollo sampling provenance.
- High-abundance candidate regions.

Use an appropriate lunar coordinate reference system.

Do not default to Earth's WGS84/Web Mercator assumptions.

Do not implement the full web atlas during this immediate RELAB automation phase.

---

## 24. SOFTWARE ARCHITECTURE

Reuse existing repository conventions.

Consider extending:

```text
src/lunar_m3/
├── relab/
│   ├── inventory.py
│   ├── retrieval.py
│   ├── parsing.py
│   ├── chemistry.py
│   └── eligibility.py
├── zooniverse/
│   ├── subjects.py
│   ├── rendering.py
│   ├── manifest.py
│   ├── upload.py
│   ├── exports.py
│   ├── consensus.py
│   └── evaluation.py
└── existing scientific modules
```

This structure is a proposal, not a requirement to duplicate existing modules.

Inspect the existing `scripts/apollo/` and Zooniverse pilot implementation first.

Prefer reusable package functions and small CLI entry points over large monolithic scripts.

Provide configuration files for:

- Dataset tier.
- Source commit.
- Selection rules.
- Graph dimensions.
- Graph wavelength ranges.
- Graph reflectance ranges.
- Batch size.
- Output directory.
- Scientific thresholds.
- Minimum vote count.
- Consensus rules.
- Project ID.
- Workflow ID.

Separate scientific parameters from operational settings.

---

## 25. AUTOMATED COMMAND-LINE WORKFLOW

The desired user experience is a small number of commands rather than manually running dozens of scripts.

Implement a coherent CLI or equivalent entry points supporting operations such as:

```bash
python scripts/zooniverse/build_batch.py \
    --inventory results/apollo_inventory/2026-11-23/spectrum_inventory.csv \
    --count 10 \
    --output results/zooniverse/relab_test_001
```

Then:

```bash
python scripts/zooniverse/build_batch.py \
    --inventory results/apollo_inventory/2026-11-23/spectrum_inventory.csv \
    --count 1000 \
    --output results/zooniverse/relab_batch_001
```

For optional uploads:

```bash
python scripts/zooniverse/upload_batch.py \
    --project-id 35904 \
    --manifest PATH_TO_MANIFEST \
    --dry-run
```

For classification aggregation:

```bash
python scripts/zooniverse/process_exports.py \
    --workflow-id 33410 \
    --classifications PATH_TO_EXPORT \
    --subject-index PATH_TO_INDEX
```

These command examples describe the intended interface.

Adapt filenames and arguments to existing repository conventions.

Document the actual implemented commands and verify them before reporting completion.

---

## 26. TESTING AND VALIDATION

Preserve existing tests.

Add targeted tests covering:

- Exact Lucey equation reproduction.
- Angle units.
- Fe-to-FeO-equivalent conversion.
- Negative prediction preservation.
- Invalid denominator rejection.
- Exact native wavelength extraction.
- Unsupported wavelength handling.
- XML parser correctness.
- Duplicate measurement detection.
- Chemistry linkage scope.
- Previous exclusion preservation.
- Parent-grouped dataset partitioning.
- Graph creation.
- Manifest completeness.
- Image and metadata correspondence.
- Prevention of answer leakage.
- Upload dry-run behavior.
- Classification JSON parsing.
- Duplicate classification handling.
- Consensus aggregation.
- Idempotent export processing.

Use synthetic fixtures only for software tests.

Never include synthetic spectra in actual research subject sets.

Visually inspect representative generated graphs.

Verify image sizes and numerical correspondence to native measurements.

Run the existing test suite and report actual results.

The November 23 report states that 68 tests passed in its environment. Re-run the appropriate tests rather than assuming the same result still holds.

---

## 27. IMPLEMENTATION ORDER

Execute the project in the following order.

### Phase 0 — Repository audit

Inspect the current local repository and report:

- Existing reusable components.
- Existing downloaded datasets.
- Existing Lucey implementation.
- Existing 30-spectrum Zooniverse pilot.
- Relevant untracked files.
- Missing components.
- Scientific blockers.

Avoid unnecessary reimplementation.

### Phase 1 — Numerical reproduction

Reproduce the November 23 Lucey diagnostic in a new output directory.

Verify that the original equation and reported methodological restrictions are preserved.

Explain any numerical differences.

### Phase 2 — Ten-graph prototype

Generate ten real RELAB graphs.

Prefer appropriate specimens with documented collection provenance.

Include the previously used measurement `c1ls60` where eligible.

Its upstream association is Apollo parent 15601, specimen 15601,340, with a reported FeO claim of 19.79 wt%.

Do not treat that upstream claim as independently verified chemistry.

Also investigate `c2ls34` as a parsing and retrieval example.

Its material type is rock chips, so do not automatically treat it as a soil-calibration reference.

Produce:

- Ten volunteer-facing PNGs.
- Upload manifest.
- Private metadata index.
- Conditional Lucey predictions.
- Research-facing diagnostics.
- Eligibility report.

Inspect the actual images.

### Phase 3 — Expand to 100 graphs

Verify batch processing, caching, output consistency, graph readability and metadata integrity.

Determine actual storage requirements and runtime.

### Phase 4 — Scale toward 1,000 graphs

Generate as many unique eligible graphs as the chosen criteria allow, up to 1,000.

Report exact counts and reasons for any shortfall.

Do not silently relax scientific criteria.

### Phase 5 — Upload preparation

Prepare manual upload files.

Implement and test the Panoptes uploader in dry-run mode.

Do not perform a live upload until explicitly authorized.

### Phase 6 — Classification feedback

Implement CSV/API export processing, consensus calculation and bucket organization.

Test with clearly identified synthetic classification records until real volunteer data become available.

### Phase 7 — Scientific reporting

Generate a comprehensive methods, results and limitations report.

Explain how this infrastructure will support future M³ orbital mapping.

---

## 28. REQUIRED FINAL DELIVERABLES

Provide:

1. Working automated RELAB spectral retrieval and parsing infrastructure.
2. Reused exact Lucey (1995) numerical implementation.
3. Ten validated prototype graph files.
4. Expanded graph batches up to the scientifically eligible target.
5. Zooniverse-compatible upload manifest.
6. Private research metadata and prediction dataset.
7. Lucey-plane diagnostic visualization.
8. Optional automated upload capability with dry-run support.
9. Classification export-processing module.
10. Automated consensus bucket generation.
11. Configuration files.
12. New automated tests.
13. Reproducibility manifests.
14. Updated documentation.
15. Research report explaining methods, results and limitations.
16. Exact commands for reproducing the pipeline.

Report actual implementation status.

Distinguish completed, partially completed, blocked and proposed components.

Do not report an upload or scientific result that has not occurred.

---

## 29. REQUIRED RESEARCH REPORT

Every generated research output must be accompanied by an explanation consistent with the November 23 research report.

Include:

- Executive summary.
- Plain-language explanation.
- Research objective.
- Dataset inventory.
- Source provenance.
- Exact equations.
- Chemical conversion.
- Inclusion and exclusion criteria.
- Metadata methodology.
- Graph-generation methodology.
- Actual generated subject counts.
- Scientific eligibility tiers.
- Processing runtime.
- Storage requirements.
- Test results.
- Representative graphs.
- Unresolved scientific assumptions.
- Implementation limitations.
- Zooniverse upload instructions.
- Classification retrieval instructions.
- Future orbital mapping requirements.

Explain all significant scientific and engineering decisions.

Preserve numerical failures and unresolved discrepancies rather than hiding them.

---

## 30. SAFETY AND CHANGE MANAGEMENT

Do not:

- Overwrite original research artifacts.
- Alter advisor-provided source data.
- Silently modify calibration equations.
- Generate fabricated lunar spectra.
- Invent specimen coordinates.
- Invent independently verified chemical labels.
- Treat repeated spectra as independent chemistry measurements.
- Expose private answer labels in volunteer subjects.
- Download the entire M³ orbital archive unnecessarily.
- Install unexpected dependencies without authorization.
- Commit or push changes without authorization.
- Upload to Zooniverse without authorization.
- Publish or activate the public project without authorization.

When necessary scientific or operational decisions remain unresolved, preserve the uncertainty and continue with reversible, clearly labelled development work.

---

## 31. DEFINITION OF SUCCESS

The immediate successful outcome is:

A researcher can execute an automated command that retrieves eligible lunar laboratory spectra, applies the exact previously implemented Lucey (1995) calculation, generates real spectral PNGs, preserves complete research metadata, and prepares an upload-ready Zooniverse subject set.

Volunteers should see the same classification interface already demonstrated in project 35904, workflow 33410.

Completed classifications should be retrievable and automatically organized into the professor's proposed buckets while remaining associated with original scientific records.

The pipeline should be designed to scale to 10,000 or more unique subjects when scientifically appropriate source data and platform capacity are available.

The long-term objective remains a scientifically defensible, interactive global lunar FeO atlas derived from M³ orbital observations.

Begin implementation now.

Start by auditing the existing November 23 research infrastructure and the unuploaded 30-spectrum Zooniverse pilot.

Reuse completed work. Generate and inspect the first ten real graphs before expanding. Continue through all non-blocked implementation phases without stopping after merely proposing a plan.