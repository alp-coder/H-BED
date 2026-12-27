# Hydrogen Break-Even Distance (H-BED)

Reference computational workflow for **A Hydrogen Break-Even Distance Framework for Grid Extension and Off-Grid Hydrogen Refueling Station Planning**.

Authors: Alpaslan Demirci and Idriss Dagal.

H-BED compares feasible grid-assisted and autonomous hydrogen refueling station architectures under common hourly operation, reliability and environmental requirements. The distance is a conditional economic threshold, not an electrical connection feasibility assessment.

## Repository contents

| Location | Purpose |
|---|---|
| `hbed/` | Public pipeline, input reconstruction, reporting and validation |
| `hbed/engine/` | Byte-exact computational engine used in the reported research run; see [provenance](docs/provenance.md) |
| `inputs/` | Original co-located MERRA-2 exports, synthetic hydrogen demand, tariff, normalized profiles and time mapping |
| `configs/` | Readable research and smoke protocol descriptions |
| `scripts/` | Spyder entry point and numerical plotting code |
| `results/published/` | Immutable manuscript result tables, figures, six baseline hourly traces and audit evidence |
| `results/generated/` | New run and reproduction output, ignored by Git |
| `tests/`, `.github/workflows/` | Deterministic tests and CI configuration |
| `docs/` | Scientific scope, provenance, licensing and archival instructions |

No earlier meteorological profile is used. Some internal engine filenames and identifiers are retained solely to preserve the exact source signatures recorded in the research manifest. The public workflow and release use H-BED, with no development-series branding.

## Installation and first check

Use Python 3.11 or 3.12 (3.12.16 was used for packaging tests). From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python run_pipeline.py validate-inputs
python run_pipeline.py verify
python run_pipeline.py plan
python -m unittest discover -s tests -v
```

Numba is recommended for research-budget runs, as in the archived experiments. Alternatively, with GCC/Clang installed, install `requirements-minimal.txt` and use `--engine native`. The optional C accelerator is compiled into the private run workspace; binaries are not distributed. Python-only operation is possible but slow. Use the same engine on resume; changing engine or inputs requires a different run ID. Runtime and last-bit optimizer behavior can vary between machines and dependency versions.

## Reproduce the manuscript without optimizing

```bash
python run_pipeline.py reproduce
```

This builds ten LaTeX numerical tables and six numerical publication figures from the archived CSV evidence in `results/generated/reproduction/report-001/`. The rows of all ten tables are compared with the submitted LaTeX table files. Figure 1 is the separate conceptual TikZ source in `docs/framework.tex`. Plot source filenames and archive contents remain unchanged. Use `--report-id report-002` for another report (the pipeline refuses to overwrite a prior report).

## Run or resume new experiments

Start with a baseline smoke run:

```bash
python run_pipeline.py run --mode smoke --baseline-only --run-id trial
```

The reduced-budget smoke mode uses four particles and two iterations; do not interpret it as publication results. To test all pipeline stages with the reduced budget:

```bash
python run_pipeline.py run --mode smoke --run-id trial
```

The research-budget experiment is explicit and computationally expensive:

```bash
python run_pipeline.py run --mode research --run-id research-001 --engine numba
```

This starts the full initial study (384 distinct optimization runs; 656 mappings), verifies its completed reference library, then performs 180 candidate-seeded refinement runs and selects the final feasible cost envelopes across 338 distinct physical cases and 642 mappings. The final candidate pool contains 564 designs. Detailed settings are in `configs/publication.json`.

For long runs, progress is committed by case and optimizer generation. Stop using Ctrl+C or process interruption and repeat the identical command to resume. For planned pauses, use:

```bash
python run_pipeline.py run --mode research --run-id research-001 --engine numba --max-initial-cases 30
python run_pipeline.py run --mode research --run-id research-001 --engine numba --max-refinement-runs 20
```

The limits apply to newly completed cases/runs, not the total. Remove the limit when ready to complete the full plan. The optional `--initial-only` completes only the first stage. Use `--baseline-only` to stop after the six initial architectures. Normal execution saves numerical outputs under `results/generated/<mode>/<run-id>/initial/` and `final/`, and a private runtime snapshot under `_engine/`. Results, signatures, candidate selection and checkpoints are validated when resuming; a different run context is rejected. Run only one process per run ID. On Windows, if file replacement is blocked by file indexing, antivirus or synchronization, close open result files and rerun the same command; do not delete the committed results or shared checkpoints.

Completed independent research runs receive numerical tables and automatically scaled diagnostic figures in `report/`. New run results never replace the submitted manuscript archive. The exact manuscript-style figures are reproduced from the immutable publication data. Re-running research does not guarantee byte-identical best-found candidates: the original optimizer was finite-budget and stochastic.

### Spyder

Open `scripts/run_experiments.py` from the checkout using the Python environment installed above. Start with `ACTION = "verify"`. For optimization set `ACTION = "run"`, `MODE = "smoke"`, keep `BASELINE_ONLY = True`, and choose `ENGINE = "auto"`. For full research set `MODE = "research"`, `BASELINE_ONLY = False`, use a distinct run ID, and choose `ENGINE = "numba"`.

## Full numerical evidence

The compact repository includes all final summary tables and the six baseline hourly traces. The author-supplied complete raw archive is distributed separately as **HBED_Full_Research_Results.zip** (original archive bytes and internal checksum identifiers preserved). It contains the 338 complete hourly case records and 180 refinement trajectories, among other archived results. Download it from the accompanying archival deposition when available; then verify all records:

```bash
python run_pipeline.py verify --full-archive /path/to/HBED_Full_Research_Results.zip
```

Full raw evidence covers 2,960,880 hourly records. The original complete first-stage reference snapshot was not provided in its entirety; selected first-stage benchmark and paired-seed tables and the final candidate library are included. The current code can regenerate a new initial reference under the original protocol. No claim is made that the omitted first-stage raw bytes were independently verified.

## Data and scientific limitations

The PV and wind profiles correspond to 40.0549886° N, 26.9278292° E in Çanakkale Province, Türkiye (2025). Both are Renewables.ninja MERRA-2 point simulations; they are not spatial averages or field measurements. The original UTC sequence is cyclically shifted three hours; the first three modeled local hours wrap from the archived UTC year. The 250-vehicle hydrogen demand is synthetic, outage masks and tariff scenarios are illustrative. Only operational emissions are modeled, not life-cycle emissions. Cost parity beyond 100 km is conditional linear extrapolation; absent feasible comparators imply undefined parity. The numerical validation is not field validation.

## Citation and licenses

Please cite the associated article and the archival software release. See `CITATION.cff`. Add the final repository URL, Zenodo DOI and publication citation once assigned. The proposed software license is BSD-3-Clause; it is subject to author/coauthor approval before public release. Third-party resource data retain their own attribution and license; see [data licensing](DATA_LICENSE.md). The code license does not relicense third-party materials.

For the publication workflow see [release instructions](docs/release.md). No public repository or DOI has been created by this preparation step.
