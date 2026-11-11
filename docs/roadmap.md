# Current research roadmap

Updated 2026-11-11. Status and evidence: [documentation index](README.md).
The [earlier scaffold roadmap](archive/roadmap_pre_2026-11-11.md) is historical.

## 1. Close extraction reliability gaps

Real ENVI ingestion, source-precision preservation, Stage-1 exports and numerical
comparison infrastructure already exist. Preserve their historical evidence.
Resolve V01 RFL versus V02/V03 ancillary association and geographic alignment;
complete or explicitly document the remaining NASAView numerical comparison.
Review local, untracked GDAL evidence for provenance and safe publication before
claiming it is available on GitHub. No new full-scene export is required merely
to reorganize this repository.

## 2. Establish the Apollo data interface with ATLAS

Agree on a version-pinned laboratory dataset and preserve specimen/fraction IDs,
individual chemistry claims, units, citations, maturity and association scope.
Review direct chemistry separately from parent-associated labels. Laboratory
spectra transformed into M³ bands are not actual orbital observations.

## 3. Reproduce the Lucey comparison

Plot reviewed Apollo samples and separately identified actual M³ pixels on
R750 versus R950/R750. Use absolute reflectance and document point interpolation
versus band-response integration. Separate the 1995 elemental-Fe equation from
later FeO calibrations and our existing provisional configuration. Export plotted
values and provenance; evaluate against reviewed chemistry before orbital claims.

## 4. Evaluate transfer and optional models

Assess residuals versus maturity and material; split fitted models by Apollo
parent. Resolve missing-band compatibility before applying ATLAS models requiring
bands 1–74 to products with bad bands 1–2. Domain overlap and laboratory accuracy
do not independently validate orbital chemistry.

## 5. Interfaces and citizen science

Prototype a reviewed chemistry-transcription or spectrum-QA pilot. A Streamlit
viewer and public documentation remain future work; the optional GUI dependency
does not constitute an implemented application. Preserve scientific quality masks,
units and provenance in any interface.
