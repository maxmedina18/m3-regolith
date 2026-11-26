# Independent PDS verification — PASS

Twenty original TAB/XML files were independently retrieved from the NASA PDS
Geosciences RELAB bdr2 archive. Exact URLs, retrieval timestamps and SHA-256
checksums are in verification.json. All twenty hashes match the ATLAS copies;
all ten specimen IDs and specimen names match.

All 4,610 wavelength/reflectance pairs match native_spectra.csv exactly.
Maximum wavelength difference: 0 nm. Maximum reflectance difference: 0.
Maximum difference against arrays passed through the current graph plotting
function: 0. R750, R950, theta, elemental Fe and conditional FeO-equivalent
predictions all match exactly (maximum absolute difference 0).

The independent parser uses the TAB's declared row count and whitespace-separated
numbers, rather than the production XML fixed-byte parser. Trailing descriptive
records are not spectral rows. The first verification attempt incorrectly included
those records and failed; the corrected run preserves the declared 461 rows.

Graph s_72b7cc3ec7ff89bc is c1ls54, specimen LS-CMP-054 / Apollo 14148,178.

![PDS overlay and zero residuals](c1ls54_overlay.png)

Full local overlays and per-point residuals are under
results/zooniverse/2026-11-26_pds_verification_v2/. Raw independent files remain
separate under data/reference/pds_relab_independent/. Neither is committed.

Our graphs use shared 300–2600 nm and 0–0.3986928 reflectance axes, fixed dimensions,
reference markers and consistent styling. Different axis limits, aspect ratios,
line thicknesses, tick placement and labels can make numerically identical spectra
look different. PDS-rendered images were not downloaded or pixel-compared here;
these are rendering explanations, not verified claims about every PDS display setting.

This validates source fidelity, not FeO accuracy, maturity independence, chemistry
fraction matching, orbital calibration or NASAView. Plotting arrays were recreated
through the same renderer; no retrospective extraction of numbers from PNG pixels
was attempted. No public Zooniverse upload or production expansion occurred.

## Clean-checkout reproduction

With the project's declared dependencies installed, run from repository root:

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 scripts/zooniverse/prepare_inputs.py
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 scripts/zooniverse/build_batch.py --count 10 --output results/zooniverse/reproduced_pilot
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 scripts/zooniverse/verify_pds.py --pilot results/zooniverse/reproduced_pilot --output results/zooniverse/reproduced_pds_verification
PYTHONPATH=src MPLCONFIGDIR=/tmp/m3-zooniverse-mpl python3 -m pytest -q
```

Preparation downloads only pinned inventory/native subset dependencies, verifies
checksums and regenerates local baselines. Historical directories are not replaced.
Source URLs and hashes, rather than bulk data or answer keys, are published.

## Checkpoint software validation

89 tests pass in both the working repository and a clean staged-file export.
The latter fetched all pinned dependencies, regenerated local baselines and
produced byte-identical ten PNGs plus upload manifest. Use Python 3.11.9 with the
project dependencies activated; a different system Python initially lacked TLS
certificates and pytest. Certificate checks were not bypassed. Both working-tree
and staged `git diff --check` pass.
