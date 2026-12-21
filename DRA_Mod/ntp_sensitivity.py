#!/usr/bin/env python3
"""
NTP abort-stage sensitivity sweep
=================================

Question answered
-----------------
How does the ABORT WINDOW change as the dedicated stage's LH2 load (and the
tank mass-scaling assumptions that go with it) are varied?

    abort window = the last abort day (days after TMI) up to which the
                   configuration still has at least the delta-v needed to
                   get back to Earth.  Counted continuously from day 1.

    REQUIRED delta-v  <-  patched_conic_3.py  (Lambert abort model)
    AVAILABLE delta-v <-  delta_v.py          (rocket equation, 4 modes)
    STAGE MASS        <-  delta_v.stage_dry_mass()  (tank scaling model)

Design variables that are swept
-------------------------------
  * the LH2 loaded in the dedicated stage (the main design choice), and
  * the dedicated TANK MASS, which follows from the LH2 load by geometric
    similarity,
        m_tank = 5.4 t * (LH2 / 25 t) ** (2/3)
    anchored at the 25 t / 5.4 t baseline (the DRA drop-tank ratio).
The engine, shield, ZBO and structure (7.6 t) are held FIXED, so the dry
stage is 7.6 t + the tank (13.0 t at the baseline).

How it works (why it is fast)
-----------------------------
The required delta-v depends only on the trajectory, not on the vehicle, so
it is computed ONCE (a few tens of Lambert searches, ~15 s) and cached to
disk.  Every sweep point then only needs the rocket equation (milliseconds),
and the abort window is read off where available delta-v crosses the
required-delta-v curve.  The curve is linearly interpolated between the
REQ_DAYS grid points; it is convex, so this slightly over-states the required
delta-v between points (conservative for the window).

How to run
----------
Put this file in the same folder as delta_v.py and patched_conic_3.py, then

    python ntp_sensitivity.py                 # full study, shows figures
    python ntp_sensitivity.py --no-show       # same, just save everything
    python ntp_sensitivity.py --recompute     # ignore the cached required-dv curve

Edit the CONFIGURATION block to change what is swept.  SWEEP is a full
factorial over any parameters named in BASELINE; PRIMARY_AXIS is the one
drawn on the x axis, every other swept parameter becomes a family of lines
(first one -> colour, second -> line style, third -> marker).

Outputs (in OUT_DIR)
--------------------
  required_dv_<case>.json / required_dv_curve.csv   the cached required curve
  sensitivity_sweep.csv      every sweep point x mode: dv, window, masses, ...
  sensitivity_min_lh2.csv    smallest (and largest) dedicated LH2 that covers
                             each target abort day, per mode
  sensitivity_tornado.csv    one-at-a-time swings of the window
  sensitivity_feasibility_grid.csv   every (LH2, mode, abort day):
                             required, available, margin, feasible
  fig_window_vs_lh2.*        abort window vs LH2 and vs total stage mass
  fig_mode_comparison.*      abort window of all four thrust modes vs LH2
  fig_tank_scaling.*         how tank mass / dry mass scale with LH2 (the model)
  fig_margin_map.*           delta-v margin over (abort day, LH2), all four modes
  fig_min_lh2_vs_day.*       LH2 needed to cover each abort day
  fig_dv_vs_lh2.*            available dv vs LH2 against required dv
  fig_tornado.*              one-at-a-time sensitivity of the window

Assumptions carried over from the rest of the pipeline: impulsive burns, no
gravity/steering losses, Sun-centred two-body trajectories, required dv =
minimum over the return-time window.  The 2/3 tank-scaling exponent is a modelling
assumption (geometric similarity), NOT a published number.
"""

import argparse
import contextlib
import csv
import io
import itertools
import json
import os
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import delta_v as ntp
import patched_conic_3 as pc

# =====================================================================
# CONFIGURATION
# =====================================================================

# ---- Required-delta-v side (patched_conic_3.py) ----------------------
REQUIRED_CASE = ("realistic", "lambert")     # (model, outbound) as in pc.RUN_CASES

# Abort days at which the Lambert search is run.  The window is found by
# interpolating between these, so keep them dense where the answer lives.
# The last entry is the longest window the study can report ("censored").
REQ_DAYS = [1, 2, 3, 5, 7, 10, 14, 18, 22, 26, 30, 35, 40, 45, 50,
            60, 70, 80, 90, 100, 110, 120, 135, 150, 165, 180]

RETURN_MIN_DAYS = None        # None -> keep patched_conic_3.py's value
RETURN_MAX_DAYS = 400         # crew-relevant cap on return time (same as the driver)
USE_CACHE = True              # reuse the saved required-dv curve if nothing changed

# ---- Vehicle model (delta_v.py) --------------------------------------
# Every key here can be swept or used in the tornado.  The DRA vehicle mass is
# built as dra_dry_kg + dra_core_lh2_kg (125 t + 62 t = the 187 t in delta_v.py),
# so changing the core LH2 changes the vehicle mass consistently.
BASELINE = {
    "ded_prop_kg":     25000.0,   # LH2 loaded in the dedicated stage
    "dra_core_lh2_kg": 62000.0,   # LH2 left in the DRA core stage at abort
    "dra_dry_kg":      125000.0,  # DRA vehicle mass without core LH2 (post-TMI)
    "isp_s":           900.0,
    "dv_margin":       0.0,       # extra dv required on top of the minimum (0.05 = 5 %)
}
THRUST_PER_ENGINE_N = 25000.0 * ntp.LBF_TO_N
NTP_EXTRA_KWARGS = {}             # passed to delta_v.run_abort_burn (e.g. reserve fractions)
REQUIRE_ENGINE_LIFE = True        # a mode over its engine-life limit counts as infeasible

# ---- THE SWEEP (full factorial over everything listed) ----------------
SWEEP = {
    "ded_prop_kg": [t * 1000.0 for t in range(5, 65, 5)],   # 5 ... 60 t of LH2
}
PRIMARY_AXIS = "ded_prop_kg"      # x axis of the window plots (must be in SWEEP)

# ---- Analysis / plot settings -----------------------------------------
PLOT_MODES = ("sequential", "all_four")   # the two modes that depend on the stage
TARGET_DAY = 30                           # reference abort day drawn on the window plots
MIN_LH2_TARGET_DAYS = [10, 20, 30, 45, 60, 90]   # rows of the min-LH2 table
MIN_LH2_PLOT_MAX_DAY = 120                # x range of the min-LH2 curve figure
LH2_SCAN_KG = (1000.0, 100000.0, 500.0)   # (lo, hi, step) dense scan for min-LH2 / maps
HEAT_MAX_DAY = 120                        # x range of the margin map
HEAT_CLIP_KMS = 1.0                       # colour scale of the margin map is +/- this
DV_VS_LH2_DAYS = [10, 30, 60, 90]         # required-dv reference lines
MATRIX_DAYS = [5, 10, 20, 30, 45, 60, 90, 120]   # columns of the printed margin matrix
MAP_MODES = None                          # None -> all four modes on the margin map

# One-at-a-time sensitivity of the window: name -> (low, high), around BASELINE.
# The tank mass follows the LH2 load (geometric scaling), so it is not an
# independent entry here: "ded_prop_kg" already moves the tank with it.
# Ranges are judgement calls (Isp high end is the 941 s composite-fuel figure
# from the DRA 5.0 NTR paper; the rest are +/- ranges chosen for the study).
TORNADO = {
    "ded_prop_kg":     (20000.0, 30000.0),
    "dra_core_lh2_kg": (55800.0, 68200.0),
    "dra_dry_kg":      (115000.0, 135000.0),
    "isp_s":           (880.0, 941.0),
    "dv_margin":       (0.0, 0.05),
}
TORNADO_MODES = ("sequential", "all_four")

# ---- Output -----------------------------------------------------------
OUT_DIR = os.path.join("figures", "sensitivity")
FIG_FORMATS = ("png", "pdf")      # png for slides, pdf (vector) for the paper
FIG_DPI = 300
SHOW_FIGURES = True

MODES = ntp.MODES                 # ("dedicated", "dra", "sequential", "all_four")

# =====================================================================
# LABELS AND STYLE
# =====================================================================

LABELS = {
    "ded_prop_kg": "Dedicated-stage LH2",     "dra_core_lh2_kg": "DRA core LH2", "dra_dry_kg": "DRA dry mass",
    "isp_s": "Isp", "dv_margin": "required-dV margin",
}
SHORT = {
    "ded_prop_kg": "LH2", 
    "dra_core_lh2_kg": "core LH2", "dra_dry_kg": "DRA dry",
    "isp_s": "Isp", "dv_margin": "margin",
}

# Validated categorical slots 1-8 (dataviz reference palette, light surface).
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600",
         "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODE_COLOR = {"sequential": SLOTS[0], "all_four": SLOTS[1],
              "dra": SLOTS[2], "dedicated": SLOTS[3]}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LINESTYLES = ["-", "--", ":", "-."]
MARKERS = ["o", "s", "D", "v"]

def fmt_val(key, v):
    if key.endswith("_kg"):
        return f"{v / 1000:g} t"
    if key == "dv_margin":
        return f"{v * 100:g} %"
    return f"{v:g}"

def setup_style():
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "figure.facecolor": "white",
        "axes.facecolor": "white", "legend.frameon": False,
    })

# =====================================================================
# SMALL HELPERS
# =====================================================================

OTHER_AXES = []          # swept parameters other than PRIMARY_AXIS (set in main)
REQ = {}                 # required-dv curve (set in main)

def case_tag():
    return pc.case_label(*REQUIRED_CASE).replace("/", "_")

def make_params(**over):
    unknown = set(over) - set(BASELINE)
    if unknown:
        raise KeyError(f"unknown parameter(s): {sorted(unknown)}; valid: {sorted(BASELINE)}")
    p = dict(BASELINE)
    p.update(over)
    return p

def combo_label(combo):
    if not combo:
        return "geometric tank scaling"
    return ", ".join(f"{SHORT[k]} {fmt_val(k, v)}" for k, v in zip(OTHER_AXES, combo))

def combo_style(combo, mode=None):
    """(colour, linestyle, marker) for a combo of the non-primary axes."""
    if not combo:
        return MODE_COLOR.get(mode, SLOTS[0]), "-", "o"
    idx = [SWEEP[k].index(v) for k, v in zip(OTHER_AXES, combo)]
    if idx[0] >= len(SLOTS):
        raise ValueError(f"{OTHER_AXES[0]} has more than {len(SLOTS)} values; cannot colour them")
    ls = LINESTYLES[idx[1] % len(LINESTYLES)] if len(idx) > 1 else "-"
    mk = MARKERS[idx[2] % len(MARKERS)] if len(idx) > 2 else "o"
    return SLOTS[idx[0]], ls, mk

def save_fig(fig, stem):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in FIG_FORMATS:
        path = os.path.join(OUT_DIR, f"{stem}.{ext}")
        fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
        print(f"Wrote {path}")

def write_csv(name, header, rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"Wrote {path}")

# =====================================================================
# REQUIRED DELTA-V CURVE  (computed once, cached)
# =====================================================================

def _cache_meta():
    src = pc.__file__
    return {
        "case": list(REQUIRED_CASE), "req_days": REQ_DAYS,
        "return_window": [pc.RETURN_MIN_DAYS, pc.RETURN_MAX_DAYS, pc.RETURN_STEP_DAYS],
        "tmi_vinf": pc.TMI_VINF, "outbound_days": pc.DRA_OUTBOUND_DAYS,
        "launch_date": pc.LAUNCH_DATE, "max_arrival_vinf": pc.MAX_ARRIVAL_VINF,
        "pc_size": os.path.getsize(src), "pc_mtime": int(os.path.getmtime(src)),
    }

def required_curve(recompute=False):
    """Required abort dv (km/s) vs abort day, for REQUIRED_CASE."""
    if RETURN_MIN_DAYS is not None:
        pc.RETURN_MIN_DAYS = RETURN_MIN_DAYS
    if RETURN_MAX_DAYS is not None:
        pc.RETURN_MAX_DAYS = RETURN_MAX_DAYS
    meta = _cache_meta()
    path = os.path.join(OUT_DIR, f"required_dv_{case_tag()}.json")

    if USE_CACHE and not recompute and os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        if saved.get("meta") == meta:
            print(f"Using cached required-dv curve: {path}")
            return {k: (np.array(v) if isinstance(v, list) else v)
                    for k, v in saved["curve"].items()}
        print("Cached required-dv curve is out of date; recomputing.")

    model, outbound = REQUIRED_CASE
    pc.configure(model, outbound)
    launch = pc.t_to_date(pc.T_LAUNCH) if model == "realistic" else None
    print(f"Computing required dv for {pc.case_label(model, outbound)}"
          + (f" (TMI {launch})" if launch else "")
          + f", return window {pc.RETURN_MIN_DAYS}-{pc.RETURN_MAX_DAYS} d ...")
    days, dv, ret, vinf = [], [], [], []
    for d in REQ_DAYS:
        try:
            r = pc.calculate_return(d)
        except (ValueError, RuntimeError, OverflowError) as err:
            print(f"  day {d}: no solution ({err})")
            continue
        days.append(d)
        dv.append(r["delta_v"])
        ret.append(r["return_days"])
        vinf.append(r["v_inf_arrival"])
        print(f"  day {d:4d}: {r['delta_v']:.3f} km/s, return {r['return_days']} d")
    if len(days) < 2:
        raise RuntimeError("Fewer than two required-dv points; cannot build a curve.")
    curve = {"days": days, "dv": dv, "return_days": ret, "v_inf": vinf,
             "launch": launch, "label": pc.case_label(model, outbound)}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"meta": meta, "curve": curve}, f)
    return {k: (np.array(v) if isinstance(v, list) else v) for k, v in curve.items()}

def req_at(day):
    """Required dv (km/s) at an abort day (linear interpolation)."""
    return np.interp(day, REQ["days"], REQ["dv"])

# =====================================================================
# AVAILABLE DELTA-V AND THE ABORT WINDOW
# =====================================================================

def evaluate(p):
    """Stage mass + available dv for all four modes at one parameter set."""
    stage = ntp.stage_dry_mass(p["ded_prop_kg"])
    m_dra = p["dra_dry_kg"] + p["dra_core_lh2_kg"]
    modes = {}
    for mode in MODES:
        with contextlib.redirect_stdout(io.StringIO()):          # delta_v.py is chatty
            r = ntp.run_abort_burn(
                mode, p["isp_s"], m_dra, p["dra_core_lh2_kg"],
                stage["dry_kg"], p["ded_prop_kg"],
                thrust_per_engine_N=THRUST_PER_ENGINE_N, **NTP_EXTRA_KWARGS)
        modes[mode] = {"dv": r["delta_v_km_s"], "life_ok": bool(r["within_engine_life"]),
                       "burn_min": r["total_burn_time_s"] / 60.0}
    return {"stage": stage, "m_dra": m_dra, "modes": modes}

def abort_window(avail_dv, life_ok, margin):
    """
    Last abort day through which `avail_dv` covers the required dv (counted
    continuously from the first REQ_DAYS entry).  Returns (days, censored):
    censored=True means it is still feasible at the end of the curve, so the
    true window is at least that long.
    """
    if REQUIRE_ENGINE_LIFE and not life_ok:
        return 0.0, False
    days = REQ["days"]
    m = avail_dv - REQ["dv"] * (1.0 + margin)
    if m[0] < 0.0:
        return 0.0, False
    bad = np.where(m < 0.0)[0]
    if bad.size == 0:
        return float(days[-1]), True
    i = bad[0]
    d0, d1, m0, m1 = days[i - 1], days[i], m[i - 1], m[i]
    return float(d0 + (d1 - d0) * m0 / (m0 - m1)), False

def fmt_window(w, censored, life_ok=True):
    if REQUIRE_ENGINE_LIFE and not life_ok:
        return "life*"
    if censored:
        return f">={w:.0f}"
    return "none" if w <= 0.0 else f"{w:.1f}"

# =====================================================================
# THE SWEEP
# =====================================================================

def run_sweep():
    keys = list(SWEEP)
    rows = []
    for vals in itertools.product(*(SWEEP[k] for k in keys)):
        p = make_params(**dict(zip(keys, vals)))
        ev = evaluate(p)
        row = {k: p[k] for k in BASELINE}
        row.update({
            "m_dra_kg": ev["m_dra"],
            "tank_kg": ev["stage"]["tank_kg"], "stage_dry_kg": ev["stage"]["dry_kg"],
            "stage_total_kg": ev["stage"]["total_kg"],
            "tank_volume_m3": ev["stage"]["tank_volume_m3"],
        })
        for mode in MODES:
            m = ev["modes"][mode]
            w, cens = abort_window(m["dv"], m["life_ok"], p["dv_margin"])
            row[f"{mode}_dv"] = m["dv"]
            row[f"{mode}_life_ok"] = m["life_ok"]
            row[f"{mode}_burn_min"] = m["burn_min"]
            row[f"{mode}_window"] = w
            row[f"{mode}_censored"] = cens
        rows.append(row)
    return rows

def sweep_csv(rows):
    cols = list(BASELINE) + ["m_dra_kg", "tank_kg", "stage_dry_kg", "stage_total_kg",
                             "tank_volume_m3"]
    for mode in MODES:
        cols += [f"{mode}_dv", f"{mode}_life_ok", f"{mode}_burn_min",
                 f"{mode}_window", f"{mode}_censored"]
    write_csv("sensitivity_sweep.csv", cols, [[r[c] for c in cols] for r in rows])

def combos_of(rows):
    return list(dict.fromkeys(tuple(r[k] for k in OTHER_AXES) for r in rows))

def rows_for(rows, combo):
    rs = [r for r in rows if tuple(r[k] for k in OTHER_AXES) == combo]
    return sorted(rs, key=lambda r: r[PRIMARY_AXIS])

def print_sweep(rows):
    print()
    print("=" * 118)
    print(f"ABORT WINDOW (days after TMI) vs {LABELS[PRIMARY_AXIS]}   "
          f"[required dv: {REQ['label']}"
          + (f", TMI {REQ['launch']}" if REQ["launch"] else "") + "]")
    print("  none = infeasible from day 1;  >=N = still feasible at the end of the "
          f"{REQ['days'][-1]:.0f}-day curve;  life* = engine-life limit exceeded")
    for combo in combos_of(rows):
        print("-" * 118)
        print(f"  {combo_label(combo) if combo else 'single case'}")
        print(f"  {fmt_name(PRIMARY_AXIS):>10} | {'tank (t)':>8} | {'dry (t)':>7} | "
              f"{'stage (t)':>9} | {'tank V (m3)':>11} | " + " | ".join(f"{m:>10}" for m in MODES))
        for r in rows_for(rows, combo):
            cells = [fmt_window(r[f'{m}_window'], r[f'{m}_censored'], r[f'{m}_life_ok'])
                     for m in MODES]
            print(f"  {fmt_val(PRIMARY_AXIS, r[PRIMARY_AXIS]):>10} | "
                  f"{r['tank_kg'] / 1000:8.2f} | {r['stage_dry_kg'] / 1000:7.1f} | "
                  f"{r['stage_total_kg'] / 1000:9.1f} | "
                  f"{r['tank_volume_m3']:11.0f} | " + " | ".join(f"{c:>10}" for c in cells))

def print_tank_model():
    fixed = (ntp.STAGE_ENGINE_KG + ntp.STAGE_SHIELD_KG + ntp.STAGE_ZBO_KG
             + ntp.STAGE_STRUCT_KG)
    print()
    print("DEDICATED-STAGE MASS MODEL  (delta_v.stage_dry_mass)")
    print(f"  tank mass = {ntp.STAGE_TANK_REF_KG / 1000:g} t x "
          f"(LH2 / {ntp.STAGE_REF_PROP_KG / 1000:g} t) ^ (2/3)   [geometric scaling]")
    print(f"  fixed, NOT swept: engine {ntp.STAGE_ENGINE_KG / 1000:g} t + shield "
          f"{ntp.STAGE_SHIELD_KG / 1000:g} t + ZBO {ntp.STAGE_ZBO_KG / 1000:g} t + structure "
          f"{ntp.STAGE_STRUCT_KG / 1000:g} t = {fixed / 1000:.1f} t")
    print(f"  baseline stage: {fixed / 1000:.1f} t fixed + {ntp.STAGE_TANK_REF_KG / 1000:g} t tank "
          f"= {(fixed + ntp.STAGE_TANK_REF_KG) / 1000:.1f} t dry at {ntp.STAGE_REF_PROP_KG / 1000:g} t LH2")
    print(f"  tank volume (reporting only): {ntp.LH2_DENSITY_KG_M3} kg/m3 LH2, "
          f"{ntp.ULLAGE_FRACTION * 100:g} % ullage")

def print_feasibility_matrix():
    """Margin (available - required dv) by LH2 load, abort day and thrust mode."""
    evs = {x: evaluate(make_params(**{PRIMARY_AXIS: x})) for x in SWEEP[PRIMARY_AXIS]}
    margin = BASELINE["dv_margin"]
    print()
    print("=" * 118)
    print("DV MARGIN (km/s) = available - required, by dedicated LH2, abort day and thrust mode")
    print("  geometric tank scaling;  + = can get home, - = cannot;  life* = engine-life limit exceeded")
    print("  (all LH2 values are in sensitivity_feasibility_grid.csv)")
    for mode in MODES:
        print("-" * 118)
        print(f"  {mode}")
        print(f"  {'LH2':>8} | " + " | ".join(f"day {d}".rjust(8) for d in MATRIX_DAYS))
        for x, ev in evs.items():
            m = ev["modes"][mode]
            cells = []
            for d in MATRIX_DAYS:
                if REQUIRE_ENGINE_LIFE and not m["life_ok"]:
                    cells.append("life*")
                else:
                    cells.append(f"{m['dv'] - req_at(d) * (1.0 + margin):+.2f}")
            print(f"  {fmt_val(PRIMARY_AXIS, x):>8} | " + " | ".join(f"{c:>8}" for c in cells))

def feasibility_grid_csv(rows):
    cols = list(BASELINE) + ["tank_kg", "stage_dry_kg", "mode", "abort_day",
                             "required_dv_km_s", "available_dv_km_s", "margin_km_s",
                             "engine_life_ok", "feasible"]
    out = []
    for r in rows:
        for mode in MODES:
            life = r[f"{mode}_life_ok"]
            for d, rq in zip(REQ["days"], REQ["dv"]):
                req = rq * (1.0 + r["dv_margin"])
                mg = r[f"{mode}_dv"] - req
                ok = bool(mg >= 0.0 and (life or not REQUIRE_ENGINE_LIFE))
                out.append([r[k] for k in BASELINE] + [r["tank_kg"], r["stage_dry_kg"], mode,
                                                       float(d), req, r[f"{mode}_dv"], mg, life, ok])
    write_csv("sensitivity_feasibility_grid.csv", cols, out)

def fmt_name(key):
    return SHORT[key]

# =====================================================================
# DENSE SCAN OVER LH2  (min-LH2 curves, margin map, dv-vs-LH2 figure)
# =====================================================================

_SCAN_CACHE = {}

def scan_prop(over):
    """Available dv for all modes on the dense LH2 grid; other params per `over`."""
    key = tuple(sorted(over.items()))
    if key in _SCAN_CACHE:
        return _SCAN_CACHE[key]
    lo, hi, step = LH2_SCAN_KG
    prop = np.arange(lo, hi + 0.5 * step, step)
    out = {"prop": prop, "margin": make_params(**over)["dv_margin"]}
    res = {m: {"dv": np.zeros(len(prop)), "life": np.zeros(len(prop), bool)} for m in MODES}
    for i, x in enumerate(prop):
        ev = evaluate(make_params(**{**over, PRIMARY_AXIS: x}))
        for m in MODES:
            res[m]["dv"][i] = ev["modes"][m]["dv"]
            res[m]["life"][i] = ev["modes"][m]["life_ok"]
    out.update(res)
    _SCAN_CACHE[key] = out
    return out

def feasible_range(prop, dv, life, req_dv):
    """(smallest, largest) LH2 [kg] for which dv covers req_dv; nan if never, inf if no upper bound."""
    m = dv - req_dv
    ok = (m >= 0.0) & (life if REQUIRE_ENGINE_LIFE else True)
    if not ok.any():
        return np.nan, np.nan
    i0 = int(np.argmax(ok))
    if i0 == 0 or m[i0 - 1] >= 0.0:
        lo = prop[i0]
    else:
        lo = prop[i0 - 1] + (prop[i0] - prop[i0 - 1]) * (-m[i0 - 1]) / (m[i0] - m[i0 - 1])
    j = len(ok) - 1 - int(np.argmax(ok[::-1]))
    if j == len(ok) - 1:
        hi = np.inf
    elif m[j + 1] >= 0.0:
        hi = prop[j]
    else:
        hi = prop[j] + (prop[j + 1] - prop[j]) * m[j] / (m[j] - m[j + 1])
    return lo, hi

def min_lh2_tables(rows):
    """Min/max dedicated LH2 per (combo, mode, target day)."""
    out = []
    for combo in combos_of(rows):
        over = dict(zip(OTHER_AXES, combo))
        sc = scan_prop(over)
        for mode in MODES:
            for day in MIN_LH2_TARGET_DAYS:
                lo, hi = feasible_range(sc["prop"], sc[mode]["dv"], sc[mode]["life"],
                                        req_at(day) * (1.0 + sc["margin"]))
                out.append((combo, mode, day, lo, hi))
    return out

def print_min_lh2(table):
    print()
    print("=" * 118)
    print("DEDICATED LH2 NEEDED TO COVER AN ABORT AT DAY N   (smallest load, t; [largest load] only if inside the swept range)")
    lo_s = LH2_SCAN_KG[0] / 1000
    print(f"  scan {lo_s:g}-{LH2_SCAN_KG[1] / 1000:g} t in {LH2_SCAN_KG[2] / 1000:g} t steps;"
          "  '--' = not reachable in the scan range;  '<=lo' = lowest scanned value suffices")
    for combo in dict.fromkeys(t[0] for t in table):
        print("-" * 118)
        print(f"  {combo_label(combo) if combo else 'single case'}")
        print(f"  {'mode':>11} | " + " | ".join(f"day {d:>3}".rjust(13) for d in MIN_LH2_TARGET_DAYS))
        for mode in MODES:
            cells = []
            for (c, m, d, lo, hi) in table:
                if c != combo or m != mode:
                    continue
                if np.isnan(lo):
                    cells.append("--")
                else:
                    s = f"<={lo / 1000:.1f}" if lo <= LH2_SCAN_KG[0] else f"{lo / 1000:.1f}"
                    if np.isfinite(hi) and hi <= max(SWEEP[PRIMARY_AXIS]):
                        s += f" [{hi / 1000:.0f}]"
                    cells.append(s)
            print(f"  {mode:>11} | " + " | ".join(f"{c:>13}" for c in cells))

def min_lh2_csv(table):
    write_csv("sensitivity_min_lh2.csv",
              [SHORT[k] for k in OTHER_AXES] + ["mode", "abort_day", "required_dv_km_s",
                                                "min_lh2_t", "max_lh2_t"],
              [list(c) + [m, d, req_at(d), lo / 1000, hi / 1000] for (c, m, d, lo, hi) in table])

# =====================================================================
# TORNADO (one-at-a-time)
# =====================================================================

def run_tornado():
    def windows(over):
        p = make_params(**over)
        ev = evaluate(p)
        return {m: abort_window(ev["modes"][m]["dv"], ev["modes"][m]["life_ok"], p["dv_margin"])
                for m in MODES}
    base = windows({})
    rows = []
    for key, (lo, hi) in TORNADO.items():
        wl, wh = windows({key: lo}), windows({key: hi})
        for mode in MODES:
            rows.append({"param": key, "mode": mode, "low": lo, "high": hi,
                         "w_low": wl[mode][0], "w_high": wh[mode][0], "w_base": base[mode][0],
                         "cens_low": wl[mode][1], "cens_high": wh[mode][1],
                         "cens_base": base[mode][1]})
    return base, rows

def print_tornado(base, rows):
    print()
    print("=" * 118)
    print("ONE-AT-A-TIME SENSITIVITY OF THE ABORT WINDOW (days after TMI)")
    print("  baseline: " + ", ".join(
        f"{k} {fmt_val(k, v)}" for k, v in BASELINE.items()))
    for mode in TORNADO_MODES:
        print("-" * 118)
        print(f"  {mode}: baseline window {fmt_window(*base[mode])} d")
        print(f"  {'parameter':>22} | {'low -> window':>22} | {'high -> window':>22} | {'swing (d)':>9}")
        rs = sorted([r for r in rows if r["mode"] == mode],
                    key=lambda r: -abs(r["w_high"] - r["w_low"]))
        for r in rs:
            print(f"  {LABELS[r['param']]:>22} | "
                  f"{fmt_val(r['param'], r['low']):>9} -> {fmt_window(r['w_low'], r['cens_low']):>8} | "
                  f"{fmt_val(r['param'], r['high']):>9} -> {fmt_window(r['w_high'], r['cens_high']):>8} | "
                  f"{abs(r['w_high'] - r['w_low']):9.1f}")

def tornado_csv(rows):
    write_csv("sensitivity_tornado.csv",
              ["mode", "parameter", "low", "high", "window_low_d", "window_high_d",
               "window_baseline_d", "swing_d"],
              [[r["mode"], r["param"], r["low"], r["high"], r["w_low"], r["w_high"],
                r["w_base"], abs(r["w_high"] - r["w_low"])] for r in rows])

# =====================================================================
# FIGURES
# =====================================================================

def fig_windows(rows):
    combos = combos_of(rows)
    n = len(PLOT_MODES)
    fig, axes = plt.subplots(2, n, figsize=(5.8 * n, 8.4), sharey=True, squeeze=False)
    xs = [("ded_prop_kg", "Dedicated-stage LH2 (t)"),
          ("stage_total_kg", "Dedicated-stage mass, dry + LH2 (t)")]
    ymax = REQ["days"][-1]
    for j, mode in enumerate(PLOT_MODES):
        for i, (xkey, xlab) in enumerate(xs):
            ax = axes[i][j]
            for c in combos:
                rs = rows_for(rows, c)
                x = np.array([r[xkey] for r in rs]) / 1000.0
                y = np.array([r[f"{mode}_window"] for r in rs])
                cens = np.array([r[f"{mode}_censored"] for r in rs])
                color, ls, mk = combo_style(c, mode)
                ax.plot(x, y, color=color, ls=ls, lw=2, label=combo_label(c))
                ax.plot(x[~cens], y[~cens], ls="none", marker=mk, ms=7, color=color,
                        mec="white", mew=1.0)
                ax.plot(x[cens], y[cens], ls="none", marker="^", ms=9, color=color,
                        mec="white", mew=1.0)
            ax.axhline(TARGET_DAY, color=INK2, lw=1, ls=":")
            ax.text(ax.get_xlim()[1], TARGET_DAY, f" {TARGET_DAY} d", va="center",
                    ha="left", color=INK2, fontsize=8, clip_on=False)
            ax.set_xlabel(xlab)
            if j == 0:
                ax.set_ylabel("Abort window (days after TMI)")
            if i == 0:
                ax.set_title(f"{mode}", loc="left", fontsize=11, fontweight="bold")
            ax.set_ylim(0, ymax * 1.04)
    if len(combos) > 1:
        axes[0][0].legend(loc="upper left", fontsize=8, title="tank-scaling case",
                          title_fontsize=8)
    fig.text(0.01, -0.005,
             f"▲ = window reaches the end of the required-dv curve (day {ymax:.0f}); true window is longer. "
             f"Required dv: {REQ['label']}"
             + (f", TMI {REQ['launch']}" if REQ["launch"] else "")
             + f", return ≤ {pc.RETURN_MAX_DAYS} d.", fontsize=8, color=INK2)
    fig.suptitle("Abort window vs dedicated-stage LH2 (top) and vs added stage mass (bottom)",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save_fig(fig, "fig_window_vs_lh2")
    return fig

def fig_margin_map():
    sc = scan_prop({})
    modes = list(MAP_MODES or MODES)
    lo = min(SWEEP[PRIMARY_AXIS])
    hi = max(SWEEP[PRIMARY_AXIS])
    sel = (sc["prop"] >= lo - 1e-6) & (sc["prop"] <= hi + 1e-6)
    prop = sc["prop"][sel] / 1000.0
    days = np.arange(1, HEAT_MAX_DAY + 1)
    reqd = req_at(days) * (1.0 + sc["margin"])
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#2370cd"])
    cmap.set_bad("#bdbdbd")
    ncols = 2 if len(modes) > 1 else 1
    nrows = -(-len(modes) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols + 1.2, 4.5 * nrows + 0.9),
                             sharex=True, sharey=True, squeeze=False)
    mesh = None
    for k, ax in enumerate(axes.ravel()):
        if k >= len(modes):
            ax.set_visible(False)
            continue
        mode = modes[k]
        M = sc[mode]["dv"][sel][:, None] - reqd[None, :]
        if REQUIRE_ENGINE_LIFE:
            M = np.where(sc[mode]["life"][sel][:, None], M, np.nan)
        mesh = ax.pcolormesh(days, prop, M, cmap=cmap, vmin=-HEAT_CLIP_KMS,
                             vmax=HEAT_CLIP_KMS, shading="nearest", rasterized=True)
        finite = M[np.isfinite(M)]
        if finite.size and finite.min() < 0.0 < finite.max():
            ax.contour(days, prop, M, levels=[0.0], colors=INK, linewidths=1.6)
        else:
            ax.text(0.5, 0.5, "cannot abort at any\nswept LH2 / abort day",
                    transform=ax.transAxes, ha="center", va="center", fontsize=10, color=INK)
        ax.axhline(BASELINE[PRIMARY_AXIS] / 1000.0, color=INK2, lw=1, ls=":")
        ax.text(HEAT_MAX_DAY, BASELINE[PRIMARY_AXIS] / 1000.0, " baseline", va="bottom",
                ha="right", fontsize=8, color=INK2)
        ax.axvline(TARGET_DAY, color=INK2, lw=1, ls=":")
        ax.set_title(mode, loc="left", fontsize=11, fontweight="bold")
        ax.grid(False)
        if k % ncols == 0:
            ax.set_ylabel("Dedicated-stage LH2 (t)")
        if k >= len(modes) - ncols:
            ax.set_xlabel("Abort day after TMI")
    cb = fig.colorbar(mesh, ax=axes.ravel().tolist(), pad=0.02)
    cb.set_label("Available − required ΔV (km/s)")
    base_txt = ", ".join(f"{SHORT[k]} {fmt_val(k, BASELINE[k])}" for k in OTHER_AXES) or "baseline"
    fig.suptitle(f"ΔV margin over abort day and dedicated LH2, by thrust mode  —  {base_txt}\n"
                 "blue = can get home, red = cannot, black line = zero margin",
                 fontsize=11, x=0.01, ha="left")
    save_fig(fig, "fig_margin_map")
    return fig

def fig_mode_comparison():
    xs_kg = SWEEP[PRIMARY_AXIS]
    xs = np.array(xs_kg) / 1000.0
    res = {m: [] for m in MODES}
    for x in xs_kg:
        p = make_params(**{PRIMARY_AXIS: x})
        ev = evaluate(p)
        for m in MODES:
            res[m].append(abort_window(ev["modes"][m]["dv"], ev["modes"][m]["life_ok"],
                                       p["dv_margin"]))
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    span = xs[-1] - xs[0]
    for m in ("sequential", "all_four", "dra", "dedicated"):
        w = np.array([a for a, _ in res[m]])
        c = np.array([b for _, b in res[m]])
        ax.plot(xs, w, color=MODE_COLOR[m], lw=2, label=m)
        ax.plot(xs[~c], w[~c], ls="none", marker="o", ms=7, color=MODE_COLOR[m],
                mec="white", mew=1.0)
        ax.plot(xs[c], w[c], ls="none", marker="^", ms=9, color=MODE_COLOR[m],
                mec="white", mew=1.0)
    groups = []
    for y, m in sorted((res[m][-1][0], m) for m in MODES):
        if groups and y - groups[-1][0][-1] < 8.0:
            groups[-1][0].append(y)
            groups[-1][1].append(m)
        else:
            groups.append(([y], [m]))
    for ys, ms in groups:
        never = all(res[m][i][0] <= 0.0 for m in ms for i in range(len(xs)))
        ax.text(xs[-1] + 0.02 * span, float(np.mean(ys)) + (4 if never else 0),
                ", ".join(ms) + ("\n(never feasible)" if never else ""),
                va="center", fontsize=9, color=INK)
    ax.axhline(TARGET_DAY, color=INK2, lw=1, ls=":")
    ax.text(xs[0], TARGET_DAY, f"{TARGET_DAY} d ", va="bottom", ha="left", fontsize=8, color=INK2)
    ax.set_xlim(xs[0], xs[-1] + 0.30 * span)
    ax.set_ylim(-4, REQ["days"][-1] * 1.04)
    ax.set_xlabel("Dedicated-stage LH2 (t)")
    ax.set_ylabel("Abort window (days after TMI)")
    ax.set_title("Abort window by thrust mode vs dedicated LH2 (geometric tank scaling)",
                 loc="left", fontsize=11)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "fig_mode_comparison")
    return fig

def fig_tank_scaling():
    x_kg = np.linspace(min(SWEEP[PRIMARY_AXIS]), max(SWEEP[PRIMARY_AXIS]), 120)
    combos = list(itertools.product(*(SWEEP[k] for k in OTHER_AXES))) if OTHER_AXES else [()]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for c in combos:
        p = make_params(**dict(zip(OTHER_AXES, c)))
        st = ntp.stage_dry_mass(x_kg)
        color, ls, _ = combo_style(c)
        kw = dict(color=color, ls=ls, lw=2, label=combo_label(c))
        axes[0].plot(x_kg / 1000, st["tank_kg"] / 1000, **kw)
        axes[1].plot(x_kg / 1000, st["tank_fraction"], **kw)
        axes[2].plot(x_kg / 1000, st["dry_kg"] / 1000, **kw)
    ref = ntp.STAGE_REF_PROP_KG / 1000
    axes[0].plot(ref, ntp.STAGE_TANK_REF_KG / 1000, "*", color=INK, ms=13, zorder=6)
    axes[0].annotate(f"anchor: {ntp.STAGE_TANK_REF_KG / 1000:g} t tank\nat {ref:g} t LH2",
                     (ref, ntp.STAGE_TANK_REF_KG / 1000), xytext=(28, -62),
                     textcoords="offset points", fontsize=8, color=INK,
                     arrowprops=dict(arrowstyle="-", color=INK2))
    axes[1].axhline(22.0 / 102.4, color=INK2, lw=1, ls=":")
    axes[1].text(axes[1].get_xlim()[1], 22.0 / 102.4, " DRA drop tank 0.215 ", ha="right",
                 va="bottom", fontsize=8, color=INK2,
                 bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    fixed = (ntp.STAGE_ENGINE_KG + ntp.STAGE_SHIELD_KG + ntp.STAGE_ZBO_KG + ntp.STAGE_STRUCT_KG) / 1000
    axes[2].axhline(fixed, color=INK2, lw=1, ls=":")
    axes[2].text(axes[2].get_xlim()[0], fixed, f" fixed hardware {fixed:.1f} t (not swept)",
                 ha="left", va="bottom", fontsize=8, color=INK2)
    axes[2].plot(ref, (fixed * 1000 + ntp.STAGE_TANK_REF_KG) / 1000, "*", color=INK, ms=13, zorder=6)
    for ax, yl, t in zip(axes, ["Tank mass (t)", "Tank mass / LH2 mass (kg/kg)", "Stage dry mass (t)"],
                         ["Tank mass", "Tank mass fraction", "Stage dry mass = fixed hardware + tank"]):
        ax.set_xlabel("Dedicated-stage LH2 (t)")
        ax.set_ylabel(yl)
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold")
    if len(combos) > 1:
        axes[0].legend(loc="upper left", fontsize=7, title="tank-scaling case", title_fontsize=7)
    fig.suptitle("Tank model (geometric scaling):  m_tank = 5.4 t × (LH2 / 25 t)^(2/3)   "
                 "(engine, shield, ZBO, structure held fixed)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    save_fig(fig, "fig_tank_scaling")
    return fig

def fig_min_lh2(rows):
    combos = combos_of(rows)
    days = np.arange(1, MIN_LH2_PLOT_MAX_DAY + 1)
    n = len(PLOT_MODES)
    fig, axes = plt.subplots(1, n, figsize=(5.8 * n, 5.0), sharey=True, squeeze=False)
    ymax = max(SWEEP[PRIMARY_AXIS]) / 1000.0
    for j, mode in enumerate(PLOT_MODES):
        ax = axes[0][j]
        for c in combos:
            sc = scan_prop(dict(zip(OTHER_AXES, c)))
            y = np.array([feasible_range(sc["prop"], sc[mode]["dv"], sc[mode]["life"],
                                         req_at(d) * (1.0 + sc["margin"]))[0] for d in days]) / 1000.0
            color, ls, _ = combo_style(c, mode)
            ax.plot(days, y, color=color, ls=ls, lw=2, label=combo_label(c))
        ax.axhline(BASELINE[PRIMARY_AXIS] / 1000.0, color=INK2, lw=1, ls=":")
        ax.text(days[-1], BASELINE[PRIMARY_AXIS] / 1000.0, " baseline", va="bottom",
                ha="right", fontsize=8, color=INK2)
        ax.axvline(TARGET_DAY, color=INK2, lw=1, ls=":")
        ax.set_xlabel("Abort day to be covered (days after TMI)")
        ax.set_title(mode, loc="left", fontsize=11, fontweight="bold")
        ax.set_ylim(0, ymax * 1.05)
        if j == 0:
            ax.set_ylabel("Minimum dedicated-stage LH2 (t)")
    if len(combos) > 1:
        axes[0][0].legend(loc="upper left", fontsize=8, title="tank-scaling case", title_fontsize=8)
    fig.suptitle("Dedicated LH2 needed to be able to abort at a given day "
                 "(y axis limited to the swept LH2 range)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    save_fig(fig, "fig_min_lh2_vs_day")
    return fig

def fig_dv_vs_lh2():
    sc = scan_prop({})
    lo, hi = min(SWEEP[PRIMARY_AXIS]), max(SWEEP[PRIMARY_AXIS])
    sel = (sc["prop"] >= lo - 1e-6) & (sc["prop"] <= hi + 1e-6)
    x = sc["prop"][sel] / 1000.0
    span = x[-1] - x[0]
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    req = sorted(req_at(d) * (1.0 + sc["margin"]) for d in DV_VS_LH2_DAYS)
    days_sorted = sorted(DV_VS_LH2_DAYS, key=lambda d: req_at(d))
    for k, (d, r) in enumerate(zip(days_sorted, req)):
        ax.plot([x[0], x[-1]], [r, r], color=INK2, lw=1, ls=":")
        close_above = k + 1 < len(req) and (req[k + 1] - r) < 0.15
        ax.text(x[-1] + 0.02 * span, r, f"required, day {d}: {r:.2f}",
                va="top" if close_above else "bottom", ha="left", fontsize=8, color=INK2)
    for mode in ("sequential", "all_four", "dra", "dedicated"):
        y = sc[mode]["dv"][sel]
        ax.plot(x, y, color=MODE_COLOR[mode], lw=2, label=mode)
        ax.text(x[-1] + 0.02 * span, y[-1], mode, color=INK, va="center", fontsize=9)
    ax.axvline(BASELINE[PRIMARY_AXIS] / 1000.0, color=INK2, lw=1, ls="--")
    ax.text(BASELINE[PRIMARY_AXIS] / 1000.0, 0.02, " baseline", va="bottom",
            ha="left", fontsize=8, color=INK2, transform=ax.get_xaxis_transform())
    ax.set_xlim(x[0], x[-1] + 0.36 * span)
    ax.set_xlabel("Dedicated-stage LH2 (t)")
    ax.set_ylabel("ΔV (km/s)")
    ax.set_title("Available ΔV vs dedicated LH2 (geometric tank scaling), against required ΔV",
                 loc="left", fontsize=11)
    ax.legend(loc="lower right", fontsize=8, bbox_to_anchor=(0.74, 0.04))
    fig.tight_layout()
    save_fig(fig, "fig_dv_vs_lh2")
    return fig

def fig_tornado(base, rows):
    n = len(TORNADO_MODES)
    fig, axes = plt.subplots(1, n, figsize=(6.6 * n, 5.2), squeeze=False)
    c_low, c_high = SLOTS[1], SLOTS[0]
    for j, mode in enumerate(TORNADO_MODES):
        ax = axes[0][j]
        rs = sorted([r for r in rows if r["mode"] == mode],
                    key=lambda r: abs(r["w_high"] - r["w_low"]))
        b = rs[0]["w_base"]
        y = np.arange(len(rs))
        d_low = np.array([r["w_low"] - b for r in rs])
        d_high = np.array([r["w_high"] - b for r in rs])
        ax.barh(y, d_low, height=0.34, color=c_low, label="low value")
        ax.barh(y, d_high, height=0.34, color=c_high, label="high value")
        for k, r in enumerate(rs):
            for d, cens in ((d_low[k], r["cens_low"]), (d_high[k], r["cens_high"])):
                if abs(d) > 1e-9:
                    ax.text(d, k + (0.0), f" {'≥' if cens else ''}{d:+.1f}" if d > 0
                            else f"{'≥' if cens else ''}{d:+.1f} ",
                            ha="left" if d > 0 else "right", va="center", fontsize=8, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{LABELS[r['param']]}\n({fmt_val(r['param'], r['low'])} / "
                            f"{fmt_val(r['param'], r['high'])})" for r in rs], fontsize=8)
        ax.axvline(0, color=INK, lw=1)
        ax.set_xlabel("Change in abort window vs baseline (days)")
        ax.set_title(f"{mode}  —  baseline window {fmt_window(b, base[mode][1])} d",
                     loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", visible=False)
        xl = ax.get_xlim()
        pad = 0.18 * (xl[1] - xl[0])
        ax.set_xlim(xl[0] - pad, xl[1] + pad)
    axes[0][0].legend(loc="lower right", fontsize=8)
    fig.suptitle("One-at-a-time sensitivity of the abort window", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save_fig(fig, "fig_tornado")
    return fig

# =====================================================================
# MAIN
# =====================================================================

def main(argv=None):
    global OUT_DIR, SHOW_FIGURES, REQ, OTHER_AXES
    ap = argparse.ArgumentParser(description="NTP abort-stage sensitivity sweep")
    ap.add_argument("--recompute", action="store_true", help="ignore the cached required-dv curve")
    ap.add_argument("--no-show", action="store_true", help="save figures but do not open windows")
    ap.add_argument("--out", default=None, help=f"output folder (default {OUT_DIR})")
    args = ap.parse_args(argv)
    if args.out:
        OUT_DIR = args.out
    if args.no_show:
        SHOW_FIGURES = False

    if PRIMARY_AXIS not in SWEEP:
        raise SystemExit(f"PRIMARY_AXIS '{PRIMARY_AXIS}' must be a key of SWEEP")
    OTHER_AXES = [k for k in SWEEP if k != PRIMARY_AXIS]
    setup_style()
    warnings.filterwarnings("ignore", message="No contour levels")

    print("NTP ABORT-STAGE SENSITIVITY SWEEP")
    print("Swept: " + "; ".join(f"{LABELS[k]} = {[fmt_val(k, v) for v in SWEEP[k]]}" for k in SWEEP))
    n_pts = int(np.prod([len(v) for v in SWEEP.values()]))
    print(f"{n_pts} sweep points x {len(MODES)} modes")
    print_tank_model()

    REQ = required_curve(recompute=args.recompute)
    write_csv("required_dv_curve.csv", ["abort_day", "required_dv_km_s", "return_days", "arrival_vinf_km_s"],
              list(zip(REQ["days"], REQ["dv"], REQ["return_days"], REQ["v_inf"])))

    rows = run_sweep()
    sweep_csv(rows)
    feasibility_grid_csv(rows)
    print_sweep(rows)
    print_feasibility_matrix()

    table = min_lh2_tables(rows)
    print_min_lh2(table)
    min_lh2_csv(table)

    base, trows = run_tornado()
    print_tornado(base, trows)
    tornado_csv(trows)

    fig_tank_scaling()
    fig_windows(rows)
    fig_mode_comparison()
    fig_margin_map()
    fig_min_lh2(rows)
    fig_dv_vs_lh2()
    fig_tornado(base, trows)

    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close("all")
    return rows

if __name__ == "__main__":
    main()
