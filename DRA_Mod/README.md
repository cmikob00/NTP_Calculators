# NTP abort-stage package

Put the four .py files in one folder (needs numpy, scipy, matplotlib only).

| file | role | changed? |
|---|---|---|
| `delta_v.py` | available delta-v (rocket equation, 4 modes) | **added** `stage_dry_mass()` (tank-scaling model). Main-block output is identical to your original (13.0 t dry at 25 t LH2). |
| `patched_conic_3.py` | required delta-v (3-D Lambert abort model) | unchanged (your latest version) |
| `ntp_abort_driver.py` | feasibility vs abort day, one configuration | one line: dry mass now comes from `stage_dry_mass()`. Output identical. |
| `ntp_sensitivity.py` | parameter sweep and abort-window study | new |

## Dedicated-stage mass model

The 13.0 t dedicated-stage dry mass at 25 t LH2 is split into

| item | mass | swept? |
|---|---|---|
| engine | 3.2 t | no |
| shield | 2.4 t | no |
| ZBO | 0.5 t | no |
| structure | 1.5 t | no |
| **fixed hardware** | **7.6 t** | no |
| LH2 tank | 5.4 t at 25 t LH2 | **yes** |

Tank mass (geometric similarity, one fixed exponent):

    m_tank = 5.4 t * (m_LH2 / 25 t) ** (2/3)

* Anchored at your baseline (25 t LH2 -> 5.4 t tank -> 13.0 t dry). 5.4/25 = 0.216 kg/kg, matching the DRA drop tank (22 t / 102.4 t = 0.215).
* Tank volume is proportional to LH2 mass and wall area to volume^(2/3), so at fixed wall thickness tank mass grows as LH2^(2/3). Doubling the LH2 adds only 59 % to the tank, and the tank fraction falls as the stage grows (0.37 kg/kg at 5 t, 0.216 at 25 t, 0.16 at 60 t).
* Idealised: no minimum-gauge walls, extra insulation or dome mass, so it is somewhat optimistic for small tanks. The exponent is a modelling assumption, not a published value.
* The exponent is the constant `STAGE_TANK_EXPONENT` in `delta_v.py`. There is no tank-factor or exponent sweep.
* Tank volume (reported only) = LH2 / (70.85 kg/m3 * 0.97 ullage).

## Run

    python ntp_sensitivity.py              # compute, print, save, show figures
    python ntp_sensitivity.py --no-show    # same, no windows
    python ntp_sensitivity.py --recompute  # force a fresh required-dv curve

First run ~20 s (required-dv curve cached in `figures/sensitivity/`); later runs ~3 s.
Edit the CONFIGURATION block: `SWEEP` (default: 12 LH2 values, 5-60 t; add any other `BASELINE` key to make it a factorial), `PRIMARY_AXIS`, `TORNADO`, `REQ_DAYS`, `RETURN_MAX_DAYS` (400).

## Outputs (`figures/sensitivity/`, PNG + PDF at 300 dpi)

* `fig_window_vs_lh2` - abort window vs LH2 and vs stage mass (sequential, all_four)
* `fig_mode_comparison` - window vs LH2, all four modes
* `fig_margin_map` - dV margin over abort day x LH2, all four modes
* `fig_min_lh2_vs_day` - minimum LH2 needed per abort day
* `fig_dv_vs_lh2` - available vs required dV
* `fig_tank_scaling` - tank mass, tank fraction and dry mass vs LH2
* `fig_tornado` - one-at-a-time sensitivities
* CSVs: `required_dv_curve`, `sensitivity_sweep`, `sensitivity_feasibility_grid` (every LH2 x mode x abort day), `sensitivity_min_lh2`, `sensitivity_tornado`

## Caveats

* Windows reaching day 180 are censored (true window longer).
* Window interpolation is conservative by ~0.3 d.
* Dedicated engine 120-min life limit caps usable LH2 near 95 t.
* Return time of flight capped at 400 d (your file has 300).
