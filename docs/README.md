# Documentation and workflow index

Updated 2026-11-11. Start with [architecture](architecture.md),
[methodology](methodology.md) and the [current roadmap](roadmap.md).

## Active extraction

The canonical package entry point is `PYTHONPATH=src python -m lunar_m3.stage1 --help`.
It supports metadata inspection/dry runs and bounded NPY/TSV exports. Supply explicit
wavelength units when the header omits them. Preserve original PDS inputs and the
unchanged advisor program; choose a new output directory for each run.

## Comparison scripts: different questions, not interchangeable commands

| Entry point | Purpose | Evidence boundary |
|---|---|---|
| `scripts/compare_original_extractors.py` | Frozen original reader versus advisor in separate processes | Historical reader behavior, including Float32 LOC conversion |
| `scripts/compare_extractors.py` | Current Stage-1 reader versus advisor, synthetic fixture and bounded real-data/ROI checks | Not the frozen-reader experiment; not NASAView |
| `scripts/validate_gdal_sources.py` | Frozen original reader versus direct GDAL ENVI reads | Independent decoding comparison; not calibration validation |
| `scripts/validate_extractor_comparison.py` | Check saved original/advisor comparison artifacts | Does not itself establish a new source extraction |
| `scripts/prepare_comparison_publication.py` | Prepare comparison artifacts for sharing | Publication utility; review outputs before publishing |
| `tests/validation/validate_stage1_source.py` | Sample source bytes versus exported TSVs | Writes a fixed historical report path; do not rerun unchanged |

Read each script's help/source and input requirements before execution. This table
is an index, not an instruction to rerun or overwrite historical results.

## Validation evidence

- [Original/advisor comparison](../results/extractor_comparison/README.md):
  recorded 935 RFL and 110 OBS values exactly equal at 11 pixels; historical LOC
  differences reflect precision loss. Wavelength agreement is a separate metadata check.
- [Advisor backend and source checks](validation/2026-10-12_stage1/README.md):
  recorded 99/99 table hashes equal and 2,310/2,310 sampled checks passed.
- Local `results/gdal_validation/`: recorded 9,435 RFL pairs at 111 pixels,
  including 222 invalid pairs, with zero mismatches. This directory was untracked
  at review time; it is not presumed published. Before publication review sensitive
  paths, reproduction commands and source provenance without altering historical evidence.

These are recorded results, not extraction runs repeated for this documentation
cleanup. NASAView numerical agreement, ancillary alignment, calibration and FeO
accuracy remain separate open questions. Unit tests are software checks.

## Apollo and Lucey research

[The repository synchronization brief](meetings/2026-11-11_repository_sync_brief.md)
identifies the inspected ATLAS version, chemistry association policy, proposed
exchange table and Lucey plot. A reviewed Apollo dataset is not yet integrated
into this repository. Parent-level chemistry is not exact-specimen chemistry;
synthetic M³ laboratory bands are not orbital measurements.

`src/lunar_m3/feo.py` and `configs/original_calibration.json` are a provisional
calibration reproduction. They must not be labelled the original 1995 Lucey
formula or validated lunar FeO. See the historical
[equation register](research/equation_register.md) for prototype context.

## Experimental and development tools

| Area / scripts | Status |
|---|---|
| `run_pipeline.py`, `run_preprocessing.py`, `run_feature_extraction.py` | Experimental normalization, smoothing and feature analysis; separate from raw extraction |
| `make_feature_maps.py`, `qa_plot_band_detection.py` | Feature diagnostics, not chemical abundance validation |
| `run_unsupervised_clustering.py`, `models/gmm_clustering.py` | Exploratory clusters, not established mineral classes |
| `run_fe_al_report.py` | Uncalibrated spectral proxies; neither measured FeO nor elemental Al |
| `models/train_classifier.py`, `models/inference.py`, `models/evaluation.py` | Generic classification utilities, not established Apollo FeO models |
| `scripts/dev/train_synthetic_baseline.py`, `src/lunar_m3/dev/` | Synthetic development/test tools, not lunar evidence |

These modules remain in place to preserve imports, tests and reproducibility.
The optional `gui` dependency installs Streamlit prerequisites only; no working
GUI is represented by that dependency declaration.

## Historical records

[The old roadmap](archive/roadmap_pre_2026-11-11.md), dated meeting notes,
`docs/research/` prototype documents and dated `results/` directories describe
specific earlier stages. Retain them as history; follow this index and the current
roadmap for priorities. Frozen reader code is intentional comparison provenance.

## Dependencies

`pyproject.toml` defines runtime requirements and optional extras.
`requirements.txt` delegates to it with `-e .`; use it from the repository root.
For development install `python -m pip install -e '.[dev]'` in your chosen
virtual environment. Run `PYTHONPATH=src python -m pytest`.
Historical environment exports remain attached to their original experiments;
the current dependency ranges are not a replacement for those recorded versions.
