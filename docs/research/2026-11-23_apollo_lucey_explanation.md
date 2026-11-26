# From Apollo sample records to a first Lucey diagnostic

**Date:** November 23, 2026. **Status:** exploratory research note, not a validated
calibration or publication. Prepared for Maximiliano Medina's research discussion.
All future generated research outputs should be accompanied by a methods/results/
limitations explanation at this level, with a short plain-language interpretation.

## Abstract

We organized the relationship between Apollo parent samples, RELAB specimens,
reflectance measurements and linked chemical claims using a pinned ATLAS export.
We then implemented the unchanged Lucey et al. (1995) two-wavelength equation using
actual native laboratory spectra. The initial candidate set comprised 35
unconsolidated-mixture spectra with upstream direct FeO-association claims.
A metadata review identified two unresolved chemistry-to-sample discrepancies,
affecting 22 spectra. A conservative screened diagnostic retained 13 spectra from
10 parents at incidence/emission/phase angles of 30/0/30 degrees. Exact native
750 and 950 nm values were available; no interpolation or fitting was needed.

Because the equation predicts elemental Fe and the reference column reports FeO,
we report a **conditional FeO-equivalent comparison**, assuming the chemistry
reports total iron expressed as FeO. That chemical basis has not been confirmed
from original analytical publications. Equal-parent-weight median predictions
have MAE 3.014, RMSE 3.311 and positive bias 3.014 FeO-equivalent percentage points.
These results establish a reproducible preliminary diagnostic and reveal data
review priorities; they do not prove or disprove maturity-independent chemistry
prediction. Only three parent-associated maturity labels are available, original
calibration overlap is unknown, and photometric conventions remain unresolved.

## 1. In plain language: what are we trying to do?

We want to know whether the way lunar soil reflects light can tell us how much
iron it contains. Laboratory Apollo samples are useful because we can potentially
pair a spectrum with an independently measured composition. We first have to make
sure that the curve and chemical measurement really describe comparable material.
Only then does testing a prediction formula become meaningful.

An incorrect chemistry link can make a good equation look bad. Reusing many curves
from one sample can make a small dataset look much larger than it is. Confusing
Fe with FeO can introduce an error even if every line of code runs correctly.
The inventory and audit are therefore part of the scientific experiment.

## 2. Vocabulary and the tables

### “Upstream maturity Is/FeO”

“Upstream” is a data-provenance term, not a kind of lunar maturity. It means the
value was supplied by the ATLAS dataset we used. It was not measured by our code
and, unless stated otherwise, has not been independently checked against its
original publication.

Is/FeO is a laboratory maturity index: a ferromagnetic-resonance intensity related
to fine metallic iron is normalized by iron content expressed as FeO. It describes
space-weathering state, not an age in years and not temperature or “thermal content.”
Larger values generally indicate greater maturity, but the measured grain fraction
and method matter. Is is not a spin-current measurement in this use.

For example, our c1ls50 record has an exact RELAB chemistry link for specimen
14141,141, but its Is/FeO=5.7 claim is associated upstream with parent 14141 and a
<1 mm soil fraction. Those evidence scopes must remain separate. We have not
proved that the maturity measurement describes the exact material used for the curve.

Sources: [Morris 1976 FMR study](https://www.lpi.usra.edu/meetings/lsc1976/pdf/1198.pdf)
and [Basu, McKay and Morris 1995](https://www.lpi.usra.edu/meetings/lpsc1995/pdf/1042.pdf).

### What does “spectrum” mean?

A spectrum is a series of measured reflectance values at different wavelengths.
Plotting those pairs produces the spectral curve. In the inventory's Spectrum
column, `c1ls50` is a RELAB measurement identifier linking to the actual `.tab` data.
It is neither an Apollo sample number nor an FeO measurement.

For example, c1ls50's XML label identifies RELAB specimen LS-CMP-050, named
14141,141, observed on 1992-10-30. Its TAB contains 461 wavelength/reflectance
records. The curve has exact measurements at 750 and 950 nm.

### Parent, specimen, fraction and associated spectra

- **Parent:** the broader Apollo catalog sample, such as 14141.
- **Specimen/subsample:** a particular catalogued portion, such as 14141,141.
- **Preparation/fraction:** physical selection such as a grain-size range or a
  mineral/magnetic separate. A subsample name alone may not encode all preparation.
- **Spectrum:** a particular reflectance measurement, such as c1ls50.

One parent can have multiple subsamples. One specimen can have multiple spectra,
including measurements made at different angles or dates. Those spectra are not
independent measurements of different lunar compositions. “Associated” means an
identity relationship is recorded; it does not automatically authorize transferring
bulk parent chemistry to every child or fraction.

### What is the spectrum inventory?

`spectrum_inventory.csv` is a catalog, one row per RELAB measurement. It records
identities, spectral-file links, wavelength coverage metadata, viewing angles,
chemistry scope, maturity availability and review status. It does not itself
contain every point of every curve.

`apollo_parent_inventory.csv` reverses the view: one row per Atlas parent, listing
which spectra in this particular export are associated with it. “No associated
spectra” means none in the examined export, not that no spectrum exists anywhere.

The new `native_spectra.csv` files DO contain the extracted wavelength/reflectance
points for the respective evaluated subsets. Distinguish the catalog from the data.

## 3. What the inventory established

Six files from ATLAS commit `b1d6f395339595af23064746ac6c86f3a5c1ad16` were downloaded
and checked against the pinned Git tree. The export contains 2,697 Atlas records
and 1,437 RELAB measurements associated with 124 Atlas parents. All measurement
IDs have corresponding TAB files in the tree. Recorded wavelength extrema bracket
750 and 950 nm for 1,130 spectra; extrema alone do not guarantee valid gap-free data.

The combined labelled dataset has 523 FeO-labelled spectra across 107 parents.
Its direct-association subset has 105 spectra across 33 parents. These include
rocks, minerals and unconsolidated mixtures. We selected all 35 records labelled
Unconsolidated Mixture before making predictions, not a hand-picked successful set.
This category is a candidate selection rule, not proof that every record is a
representative bulk soil measurement.

[Full inventory explanation](../../results/apollo_inventory/2026-11-23/README.md).

## 4. What Lucey (1995) proposes

The supplied paper is Lucey, Taylor and Malaret, *Abundance and Distribution of Iron
on the Moon*, Science 268, 1150–1153, DOI
[10.1126/science.268.5214.1150](https://doi.org/10.1126/science.268.5214.1150).
The equations below are transcribed from the user-supplied Figures 2 and 3. The
full PDF is no longer at its earlier Downloads path; we did not re-read its full
methods during this run. The supplied figures are enough for the limited equation
check, but the complete paper is needed to audit calibration conditions and samples.

The relevant hypothesis is that composition and maturation produce distinguishable
patterns on a two-dimensional spectral plane:

    x = R750
    y = R950 / R750

Here R750 means absolute reflectance at 750 nm, not reflectance normalized to a
reference wavelength and not a continuum-removed value. In Figure 2, points tend
to move toward a fitted origin as maturity increases, while the direction/angle
of the ray from that origin is associated with iron content. This is an empirical
separation hypothesis, not an exact physical law. Distance along a ray is not an
independently calibrated maturity value by itself.

The supplied 1995 equations are:

    theta = -atan((R950/R750 - 1.26) / (R750 - 0.01))
    Fe (wt%) = 17.83 * theta - 6.82

Theta is in radians. The origin is (0.01, 1.26). This run uses the printed arctangent,
not an atan2 variant, wrapped angle or fitted replacement origin. We restrict the
calculation to finite nonnegative reflectance with R750 > 0.01. No predictions are
clipped. Later Lucey-style FeO equations and our existing prototype constants are
separate models, not interchangeable versions of this test.

### Which part are we testing?

- **Composition test:** does the fixed published equation reproduce appropriate
  laboratory chemical values under a defined spectral/chemical convention?
- **Maturity test:** at comparable composition, is the inferred iron sufficiently
  insensitive to maturation? Are residuals systematically related to maturity?
- **Orbital-transfer test:** does the relationship remain useful after instrument,
  geometry, calibration and spatial-mixing differences are accounted for?

We have performed a preliminary conditional version of the first test. We have
not completed the second or third.

## 5. Methods of the new numerical diagnostic

### Inputs and provenance

We downloaded 94 files: selected native TABs and XML labels plus linked chemistry
CSVs/XMLs. Total size is 879,137 bytes. Every file was verified against its pinned
Git blob hash and assigned a SHA-256 checksum. These are copies in the ATLAS GitHub
mirror; we did not independently retrieve a second copy from the PDS archive.

The parser uses XML-defined byte offsets, fixed record lengths and field positions.
It requires explicit nanometre wavelength units and finite, strictly increasing
wavelength values. Exact 750 and 950 nm entries were present for every selected
spectrum, so no interpolation, smoothing, normalization or band convolution occurs.

We checked XML specimen identifiers and names, explicit chemistry LID references,
chemistry specimen IDs, Bulk phase rows, and numerical agreement with the direct
FeO claim. Successful machine-readable linkage is recorded separately from
scientific validity of the underlying chemical assignment.

### Chemistry basis: a necessary assumption

The paper predicts elemental Fe mass fraction. The CSV field is labelled weight
percent FeO. Using atomic masses Fe=55.845 and O=15.999:

    elemental Fe / FeO-equivalent = 55.845 / (55.845 + 15.999)
                                  = 0.7773091698680474

We divide the predicted elemental Fe by this factor to express an FeO-equivalent
prediction. This is comparable to the reference only if its FeO reporting basis
represents total iron as FeO equivalent. The XML merely says “Weight percent of
FeO”; it does not resolve total versus ferrous-only iron or metallic-iron accounting.
Therefore every reported error is conditional. Conversion is not a new assay.

### Geometry and repeated observations

Primary reporting uses incidence/emission/phase 30/0/30 degrees. This common
geometry controls one source of variation but does not prove equivalence to the
1995 reflectance calibration. We take median predictions within each parent and
give each parent one contribution to summary errors. Individual-spectrum metrics
are also preserved. No parameters were trained, tuned or refitted; these are
fixed-formula diagnostics, not cross-validation or an independent holdout test.

### Review-driven exclusion, with the first run preserved

The first pass accepted identifier/value matches and evaluated all 35 records.
The secondary notes review found:

| Spectral identity | Chemistry notes | Action |
|---|---|---|
| cqls65: Apollo 61221,115, 500–1000 µm with a plagioclase grain at center | LS-CMP-065 chemistry describes Apollo 12 mare basalt 12065 | Set aside; incompatible descriptions require source correction/reconciliation |
| 21 spectra of 62231,14 | LS-CMP-030 chemistry says Apollo 16 soil 62230 | Set aside; possible sample-family relationship requires documentation |

The first case is a strong identity conflict. The second is an unresolved explicit
ID discrepancy, not proof that the association is wrong: catalog relationships
could explain it. Neither was silently corrected. The stricter run excludes 22
spectra, leaving 13 spectra from 10 parents. All retained spectra share 30/0/30 geometry.
“Reviewed” in the folder name means this additional metadata screen, not completion
of original-publication or fraction-level validation.

## 6. Results

| Analysis | Parent count | MAE | RMSE | Bias (prediction minus reference) |
|---|---:|---:|---:|---:|
| Initial common-geometry parent medians | 12 | 3.773 | 4.616 | +1.851 |
| After explicit chemistry-ID discrepancy screen | 10 | 3.014 | 3.311 | +3.014 |

All errors are **FeO-equivalent weight-percentage points**, conditional on the
chemical-basis assumption. A 3-point error is not a 3% relative error. In the
screened parent summary every prediction exceeds its reference; maximum error is
6.388 points. R² is 0.523, but a small, possibly overlapping sample is insufficient
for a broad generalization claim. Do not compare these numbers directly to the
paper's reported elemental-Fe scatter: the units, population and statistic differ.

Examples from the screened run:

| Parent | Linked FeO claim | Conditional prediction |
|---|---:|---:|
| 14141 | 7.90 | 14.29 |
| 14148 | 10.55 | 14.33 |
| 15261 | 12.09 | 15.82 |

The initial run had negative predictions for log and svls30 (both 62231,14), with
R750 near 1. Those records were set aside because of the chemistry-ID discrepancy.
Their spectral scaling/measurement purpose also deserves review, but neither is
proven erroneous from the metadata we read. Negative results from these excluded
records are not evidence against the model on the screened subset.

Only c1ls50, c1ls54 and c1ls56 carry upstream maturity values: three parents. Their
claims are parent-associated. We do not report a maturity-independence test from
three unverified associations.

The retained measurement dates span 1992–1998. A recently maintained database does
not imply newly measured spectra. Independence from the 1995 calibration sample
set remains unchecked; “validated against modern independent data” would be false.

## 7. Interpretation: what we can and cannot conclude

We can reproduce the arithmetic of the supplied equation on archived spectra,
connect its inputs to native files, and quantify conditional disagreement with
linked chemistry. The systematic positive offset in the screened subset makes
chemical basis and photometric conventions important next checks. It is not a
reason to refit constants immediately: doing so could absorb an avoidable data or
units mismatch into the model.

We cannot yet conclude that Lucey's maturity-separation hypothesis holds or fails,
that the reported errors describe performance on independent modern samples, or
that orbital M³ FeO is accurate. No new orbital analysis was performed here.

The most concrete scientific finding is that an apparently direct machine-readable
chemistry association can still contain a contradictory physical sample description.
Checking those descriptions is necessary before treating labels as ground truth.

## 8. How to present this to the professor

Open the inventory, then the screened plot, then the two source discrepancies.

Suggested explanation:

“We first organized RELAB measurement IDs, Apollo parent and child identities,
actual spectral-file links, chemistry claims and maturity provenance. We then
selected the unconsolidated-mixture records with direct chemistry links and read
the native spectra and their XML labels. We applied the original 1995 equation
without fitting it to our data. The first diagnostic exposed two chemistry-ID
discrepancies, which we set aside in a separate preserved run. The remaining
13 spectra cover 10 parents. Under the explicitly stated FeO-equivalence assumption,
the predictions are about 3 percentage points high on average. Before interpreting
this as model performance, we need to resolve the chemistry reporting basis,
material fractions and reflectance convention.”

Ask:

1. Does the chemistry report total Fe as FeO equivalent, or ferrous FeO only?
2. Is 62230 chemistry justified for these 62231,14 spectra? What source establishes it?
3. Why does LS-CMP-065 link a 61221 spectrum to notes naming 12065?
4. Which 1995 sample IDs/calibration spectra overlap our subset?
5. Can we obtain exact-fraction maturity data for more of the retained soils?
6. Did the earlier phrase mean iron content, maturity, or thermal information?

## 9. What to reread and what to do next

Reread Figure 2 for the hypothesis, Figure 3 for the chemical output and units,
and Figures 4–5 for limits across materials and remote observations. Then read
the calibration/photometry text and references identifying the laboratory spectra
and chemical measurements. The whole PDF should be supplied again or located
before calling this a faithful full-method reproduction.

Priority order:

1. Resolve the two chemistry-ID discrepancies and total-iron reporting basis using
   the original source pages. Preserve original values and record evidence for
   accepted or rejected associations; do not patch the professor's dataset silently.
2. Confirm grain fraction and reflectance convention and expand maturity coverage.
   Identify original-calibration overlap before selecting an independent test set.
3. Repeat the frozen-formula analysis on reviewed labels, then examine residuals
   versus maturity. Only then evaluate actual orbital M³ transfer.

Zooniverse can contribute by transcribing explicit sample IDs, analytes, units and
fractions from permitted source snippets, or by describing spectral-quality features.
Experts must resolve scientific associations. The existing 30-spectrum usability
pilot is not a substitute for this chemistry audit and remains unuploaded.

## 10. Reproducibility and artifact guide

- Initial diagnostic: `results/lucey1995/2026-11-23/`; original analysis source is
  preserved there as `analysis_source.py`.
- Screened diagnostic: `results/lucey1995/2026-11-23_reviewed/`.
- Each has `metrics.json`, `provenance.json`, `per_spectrum.csv`,
  `per_parent_common_geometry.csv`, `native_spectra.csv`, `exclusions.json` and
  `lucey_plane_and_predictions.png`.
- Input hashes/URLs: `data/reference/atlas_2026-11-23/lucey_subset/manifest.json`.
- Reproduction scripts: `scripts/apollo/fetch_lucey_subset.py` and
  `scripts/apollo/test_lucey1995.py`. The latter refuses overwriting its existing
  result directory; use a new output destination for a future revision.
- Software versions, commands, script hashes and repository commit are recorded
  in provenance. No source/advisor modification, dependency installation, commit,
  push or Zooniverse upload occurred.

Validation: all 68 pytest tests passed, including six new analytic cases checking
angle units, chemical conversion, preservation of negative predictions and rejection
of unsupported/singular inputs. These tests verify implementation, not chemistry.
The run also verified all downloaded hashes, XML layout/units and the selected
specimen/LID/chemistry links. The plots were visually inspected.
