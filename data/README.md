# Input data (not distributed)

The raw input files are **not included** in this repository. They are available
from the authors on reasonable request and will be released with the
publication. Place the two files below in this `data/` directory to run the
data-dependent experiments and tests.

## `torso_scheduler_library.csv`

EQS torso coupling / scheduler library, one row per node/condition case.
Key columns consumed by the code:

| column | meaning |
| --- | --- |
| `case`, `label`, `type` | node identifier, semantic label, node class (surface / implant) |
| `depth_mm`, `condition` | receiver depth and body condition (rest / stress / sweat / ...) |
| `sched_role`, `sched_include_main` | scheduler role and whether the case is in the main set |
| `g_norm` | normalized EQS coupling used by the scheduler (dimensionless) |
| `r_norm` | normalized data-channel coupling |
| `chi_norm`, `chi_definition` | normalized load proxy and its definition |
| `p_rx_cap_norm` | normalized per-node receive-power cap |

Additional raw/intermediate columns (`s21_energy_db`, `path_loss_energy_db`,
`Q_*_norm_5mm`, calibration notes, ...) may be present and are ignored where not
needed. The required node labels are enforced in `src/bhi2026/harness/data.py`.

## `anchors_raw.csv`

Ex-vivo Δ|S21| anchors used to fit the GP observation-noise model, one row per
(frequency, condition):

| column | meaning |
| --- | --- |
| `freq_MHz` | anchor frequency (MHz) |
| `condition` | body/measurement condition |
| `hfss_delta_s21_dB` | Δ|S21| predicted by the HFSS model (dB) |
| `measured_delta_s21_dB` | Δ|S21| measured ex vivo (dB) |
| `measured_errorbar_dB` | measurement error bar (dB, used as heteroscedastic noise) |
| `abs_difference_dB` | absolute HFSS-vs-measured difference (dB) |
