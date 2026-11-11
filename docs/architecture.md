# Current architecture

Updated 2026-11-11. See [workflow and script index](README.md).

## Source decoding and extraction

- `src/lunar_m3/data_loading/pds3_envi.py` parses ENVI headers and opens read-only
  source-dtype arrays. BSQ/BIL/BIP storage is exposed as `(row, column, band)`.
  Explicit wavelength units, byte count, endian and layout checks guard decoding.
- `M3Cube` in `data_loading/m3_loader.py` packages reflectance, wavelengths in
  micrometres, header metadata and source identity. Pixel validity combines
  finite values, NoData and bad-band metadata.
- `ProductSet` in `stage1.py` uses the lower-level reader directly for RFL/LOC/OBS;
  it does not wrap all three products in `M3Cube`. It checks the VRT, records
  ancillary-version warnings and exports bounded/chunked NPY or TSV planes,
  elevation, a dictionary and provenance. LOC retains Float64 precision.
- `feo.py` retains a separate prototype reader and calibration workflow. It is
  not the canonical Stage-1 extraction entry point or a validated chemistry model.

No extraction step silently performs normalization, smoothing or continuum
removal. Array-axis rearrangement preserves source line/sample orientation.
Matching dimensions or header/VRT wavelengths does not verify spatial alignment
or independent pixel-value agreement.

## Experimental analysis

`preprocessing/` and `features/` operate on arrays. The feature pipeline receives
NoData and bad-band metadata from its calling scripts, excludes bad channels and
uses a conservative invalid-spectrum policy. Its normalization, smoothing and
continuum removal are separate from raw extraction; see [methodology](methodology.md).

`models/` contains generic classifiers and GMM clustering, not validated Apollo
FeO regression. `visualization/` supports spectra and scalar maps; a plotted
feature or cluster is not a measured chemical abundance. `dev/` contains synthetic
test/development utilities, which remain useful and must not be presented as
real lunar observations.

## Validation and evidence

`tests/` covers software regressions. `scripts/` contains several deliberately
different comparisons; consult the index before choosing one. Frozen original
reader source under `results/extractor_comparison/original_source/` is a baseline,
not the active package. The advisor file remains unchanged and locally excluded
from Git pending redistribution permission.

Historical reports and inputs are immutable evidence. New validation runs need
new output locations. In particular, `tests/validation/validate_stage1_source.py`
has a fixed historical report destination and should not be rerun unchanged.

## Dependencies and interfaces

`pyproject.toml` is the dependency source of truth; `requirements.txt` delegates
installation to it. Optional `dev` dependencies provide pytest/Jupyter. Optional
`gui` dependencies prepare for a future Streamlit interface; no GUI is claimed.
Apollo integration with ATLAS is planned through versioned data and manifests,
not by combining unrelated repository histories or silently copying labels.
