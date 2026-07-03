# Uncertainty-Aware Energy Scheduling for Body-Coupled Body-Area Networks

Reference implementation for uncertainty-aware energy scheduling over a
**body-coupled (electro-quasistatic, EQS) body-area network**, where a hub
allocates a shared energy budget across nodes whose coupling depends on an
uncertain, condition-dependent body state.

The method chain is:

1. **EQS physics-informed observation interface (GP).** A Gaussian-process
   observation model with an EQS coupling prior maps measurements to a state
   estimate, producing a forward mean/std and an inverse (state) posterior with
   calibrated uncertainty.
2. **Criticality-first lexicographic LP.** A lexicographic linear program
   allocates charge on the **posterior confidence lower bound** of the coupling,
   giving a dimensionless criticality boost `b = kappa * (1 - c) * (E_max - E_min)`
   to protect critical nodes under uncertainty.
3. **Per-slot robust feasibility certificate.** A closed-form, posterior-conservative
   certificate flags slots where the robust constraint may be violated.

This is a **code-only** release. The manuscript, figures, and curated result
tables are released separately with the publication.

## Repository layout

```
src/bhi2026/
  physics_prior.py      EQS coupling prior
  observation_gp.py     GP forward/inverse observation model
  gp_adapter.py         GPController: drives label estimation + safety reserve
  anchors.py            ex-vivo anchor handling
  certificate.py        per-slot robust feasibility certificate
  experiments.py        experiment drivers (money / kappa / ablation / certificate / time-varying)
  plots.py              figure generation
  validate_gp.py        GP leave-one-out / cross-protocol validation
  harness/              LP + simulation harness (scheduler, baselines, scenarios, metrics)
scripts/                reproduction entry points
tests/                  pytest suite
data/                   input-data schema only (raw data not distributed — see "Data" below)
```

## Install

Requires Python >= 3.9.

```bash
pip install -e .[dev]
```

Dependencies: numpy, scipy, scikit-learn, matplotlib, pandas (pytest for tests).

## Run the tests

```bash
pytest
```

`conftest.py` points the harness at `data/torso_scheduler_library.csv` via the
`IOTJ_HFSS_SCHED_LIBRARY_PATH` environment variable. The input data is **not
distributed** with this repository (see "Data"), so the tests that consume the
coupling library require those files to be placed under `data/` first;
import-level and pure-logic tests run without them.

## Reproduce the experiments

```bash
python scripts/run_paper_experiments.py    # regenerate result CSVs under results/
python scripts/print_paper_numbers.py      # print headline numbers from results/
```

Result CSVs and figures are written under `results/` (git-ignored) and are
regenerated deterministically from fixed seeds.

## Data

The input data is **not distributed** in this repository. The code expects two
files under `data/`:

- `data/torso_scheduler_library.csv` — EQS torso coupling / scheduler library
  (normalized coupling `g_norm`, load proxy, per-condition scheduler roles),
  derived from the authors' HFSS torso model.
- `data/anchors_raw.csv` — ex-vivo Δ|S21| anchors (HFSS vs. measured, with error
  bars) used to fit the GP observation noise.

See [`data/README.md`](data/README.md) for the expected column schema. These
inputs are available from the authors on reasonable request and will be released
with the publication.

## License

No license is set yet — see the note in the project before reuse.
