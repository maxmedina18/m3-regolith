# Methodology (Spectroscopy Logic)

This project focuses on interpretable, physically motivated analysis of reflectance spectra from NASA Moon Mineralogy Mapper (M³) data.

## Scope and scientific status

This document describes experimental spectral-feature analysis, not Stage-1 raw
extraction or a validated FeO method. Raw extraction preserves source values.
The Lucey plane requires absolute R750 and R950; do not substitute normalized,
smoothed feature-pipeline values without explicitly defining a separate analysis.
The FeO prototype uses a different calibration from the supplied 1995 elemental-Fe
formula. Neither is validated on orbital chemistry by reader agreement alone.

## Wavelength conventions

- Wavelengths are represented in **microns** (µm).
- M³ reflectance spectra are treated as per-pixel vectors `R(λ)`.

## Preprocessing steps

### 1) Quality screening

- Exclude header-bad bands before feature calculations; pass NoData metadata explicitly.
- Reject retained spectra containing nonfinite, NoData or negative values; reject
  entirely nonpositive spectra and those with fewer than five retained bands.
- Rejected pixels receive NaN features. Missing reflectances are not imputed.
- `continuum_remove_linear` returns NaN results for nonfinite input reflectance.

### 2) Normalization

Normalization reduces brightness effects so absorption behavior is comparable.

Implemented options:
- Unit scaling by median reflectance within a reference window.

### 3) Smoothing (Savitzky–Golay)

Smoothing reduces high-frequency noise while preserving band shapes. A Savitzky–Golay filter is used because it is linear and locally polynomial, making it easy to reason about.

### 4) Continuum removal

Continuum removal isolates absorption band shapes by dividing the spectrum by a fitted continuum over a wavelength interval.

In Phase 1+, continuum is approximated using a straight-line continuum between band endpoints. This is a development-friendly method that is transparent and testable.

Key update:
- Continuum removal now happens **before** band measurements, and band endpoints are detected automatically (see below) rather than always using fixed windows.

### 5) Instrument join mitigation (~1.34 µm)

Instrument-join interpolation is **disabled by default**:
`FeatureConfig.join_region_um = None`. A universal correction near 1.34 µm is
not established by this repository's validation and must not be assumed necessary
for every M³ product.

If explicitly enabled with a justified wavelength interval, the experimental
routine interpolates across that interval and applies `join_downweight=0.2`
during slope fitting. Record the interval and scientific justification. This
transformation is never part of raw Stage-1 extraction.

## Features

Features are extracted around two physically motivated absorptions:

- **~1 µm band** (iron-related absorptions; mafic minerals): search window `0.85–1.30 µm`
- **~2 µm band** (iron-related absorptions; pyroxene-related): search window `1.70–2.50 µm`

### Automated band detection

Within each search window, the pipeline:

1) Performs a seed continuum removal over the search window.
2) Detects the band minimum and refines the band center via a local parabola fit.
3) Estimates left/right band edges by finding where continuum-removed reflectance returns near baseline (`~1.0 ± tol`).
4) Re-runs continuum removal using the detected edges.
5) Measures band depth/center/area within the detected band interval.

The detector excludes a configured join interval only when one is supplied.

Implemented feature families:

- **Band center**: wavelength of minimum continuum-removed reflectance in a window
- **Band depth**: `1 - min(R_c)` where `R_c` is continuum-removed reflectance
- **Band area**: numerical integral of `(1 - R_c)` across the window
- **Spectral slope**: weighted linear fit slope `dR/dλ` in a window (with join downweighting)
- **Reflectance ratios**: simple ratios at diagnostically useful wavelengths

Additional band geometry outputs (per pixel):
- Detected band bounds: `band1_left_um`, `band1_right_um`, `band2_left_um`, `band2_right_um`

## Baseline modeling

Generic classifier utilities can be trained on feature vectors; they do not establish Apollo chemistry labels or validated mineral classes.

Supported models:
- Logistic Regression (interpretable linear decision surface)
- Random Forest (nonlinear baseline, feature importance)
- SVM (margin-based baseline)

Supervised labels for real pixels are not assumed. Downstream analysis is designed to work with physics-informed features and can be paired with unsupervised clustering or weak supervision.

## Validation philosophy

- Engineering validation: tests for deterministic outputs, shape handling, numerical stability.
- Scientific sanity checks: confirm band centers fall within plausible windows and band depths are non-negative.
