"""Carousel filter sizing: stations, chambers and chamber size, with a
data checklist.

For a slurry flow and a stage (index) time T this works out how big each
chamber must be and how many stations the carousel needs:

    chambers = filtration stations + wash stations + deliquoring stations
               + 1 discharge station

(a carousel has one chamber per station). It uses the same lumped cake
physics as ``CustomUnitOps/CarouselFilter_Refactored.py``, so a size it
recommends can be checked by running W01R / W01H with it (``--verify``).

Every input is a ``Param`` that records where its value came from. Values
that are simulated, estimated from a correlation, assumed, or still missing
are listed at the end with the experiment that would supply them and the
results they decide.

Calculation (per carousel, per charge = one stage time of feed)
---------------------------------------------------------------
    solids per charge      M_s = m_s T,  liquid V_l = m_l T / rho_l
    cake volume            V_c = M_s / (rho_s (1 - eps))
    chamber area           A = max(V_c / H_cake,max , V_slurry / H_fill,max)
                           -> parallel carousels if D > D_max
    cake loading           w = M_s / A,  cake height H_c = V_c / A
    filtrate per area      v = (V_l - eps V_c) / A
    cake formation         t_f = mu v (alpha w / 2 + R_m) / dP_f
    dilution wash          r = exp(-V_w / (eps H_c))  ->  V_w = -ln(r) eps H_c
                           t_w = V_w mu_w (alpha w + R_m) / dP_w
    deliquoring            S* = (S - S_inf) / (1 - S_inf),
                           q = S*^3.4 (dP_d - p_th) / (mu_w (alpha w + R_m))
                           t_d = eps H_c (1 - S_inf) (S*_t^-2.4 - 1) / (2.4 K)
    stations per duty      n = ceil(safety t / T)

Run it with::

    python carousel_sizing.py            # size W01R and W01H
    python carousel_sizing.py --verify   # ... and simulate both at that size
    python carousel_sizing.py W01H       # one train only

Units: m, kg, s, Pa, um for crystal size.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent           # Project work/CarouselSizing
PROJECT = HERE.parent                            # Project work

GRAVITY = 9.81
PERMEABILITY_EXPONENT = 3.4                      # as the carousel model

# ---------------------------------------------------------------- data status
# How much a value can be trusted, by where it came from.
SOURCES = {
    "measured": ("OK", "measured"),
    "spec": ("OK", "product / process spec"),
    "vendor": ("OK", "equipment vendor"),
    "database": ("OK", "compound database"),
    "simulated": ("CHECK", "flowsheet simulation"),
    "estimated": ("ESTIMATE", "correlation"),
    "assumed": ("ASSUMED", "assumed default"),
    "missing": ("MISSING", "placeholder, no data"),
}
NEEDS_DATA = {"simulated", "estimated", "assumed", "missing"}


@dataclass
class Param:
    """One sizing input and where its value came from."""

    value: float | None
    unit: str
    source: str
    label: str
    note: str = ""

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError(f"unknown source {self.source!r}")

    @property
    def needs_data(self) -> bool:
        return self.source in NEEDS_DATA


# What gives each input. Keys are experiment ids used in EXPERIMENT_OF.
EXPERIMENTS = {
    "E1": ("Leaf / Nutsche filtration test",
           "Filter real slurry at constant pressure at 2-3 pressures "
           "(e.g. 0.3, 0.6, 1.0 bar); log filtrate volume V against time. "
           "t/V against V is a line: slope -> alpha (and alpha vs dP -> cake "
           "compressibility), intercept -> R_m on the intended cloth. Weigh "
           "the cake wet and dry and measure its height -> porosity eps. "
           "Note whether the filtrate is clear (solids loss)."),
    "E2": ("Deliquoring (gas blow-through) test",
           "On the E1 cake, blow gas at 2-3 pressures and sample LOD against "
           "time; also log the gas flow. LOD plateau -> S_inf; the lowest "
           "pressure that drains the cake -> p_th; the curve shape -> the "
           "permeability exponent (model uses 3.4). Gas flow sizes the "
           "vacuum pump / compressor."),
    "E3": ("Wash test",
           "On a saturated E1 cake, add wash solvent at the wash pressure "
           "and collect the wash filtrate in fractions; assay the key "
           "impurities (HPLC / conductivity). Impurity against wash ratio "
           "gives the wash curve: dilution (exp) vs displacement (plug) and "
           "the wash ratio needed for the impurity spec."),
    "E4": ("Solubility in wash solvent",
           "Solubility of the product crystals in the wash solvent (and in "
           "the mother liquor) at the filter temperature: sets the yield "
           "lost to the wash and whether the wash must be chilled. The "
           "model's solubilities have no temperature term."),
    "E5": ("Liquor physical properties",
           "Viscosity and density of the mother liquor and the wash at the "
           "filter temperature (viscometer, density meter); surface tension "
           "(tensiometer). The database has no surface tension, so "
           "PharmaPy's default is used for S_inf and p_th."),
    "E6": ("Particle size of the real slurry",
           "Laser diffraction / microscopy of the slurry as it reaches the "
           "filter (and of the cake, for breakage). Replaces the simulated "
           "CSD that alpha, S_inf and p_th are estimated from."),
    "S1": ("Product / downstream spec (decision, not an experiment)",
           "Target cake LOD (what the dryer or the next unit accepts) and "
           "the allowed impurity in the cake liquid, as a fraction of the "
           "mother liquor's."),
    "V1": ("Equipment limits (vendor)",
           "Allowed pressure drop, chamber diameter range, chamber depth "
           "(slurry fill height), max / min cake height, shortest index "
           "time, discharge method."),
    "F1": ("Flowsheet feed",
           "Slurry flow and composition come from the flowsheet model; "
           "confirm with plant / pilot data (mass flow, % solids)."),
}

EXPERIMENT_OF = {
    "liquid_mass_flow": "F1", "solid_mass_flow": "F1",
    "liquid_density": "E5", "liquid_viscosity": "E5",
    "surface_tension": "E5", "solid_density": "E5",
    "wash_density": "E5", "wash_viscosity": "E5",
    "alpha": "E1", "resist_medium": "E1", "porosity": "E1",
    "sat_inf": "E2", "p_thresh": "E2",
    "impurity_remaining": "S1", "target_lod": "S1",
    "wash_efficiency": "E3", "wash_solubility": "E4",
    "csd": "E6",
    "cycle_time": "V1", "dP_filter": "V1", "dP_wash": "V1",
    "dP_deliquor": "V1", "max_dP": "V1", "max_cake_height": "V1",
    "min_cake_height": "V1", "chamber_depth": "V1",
    "max_chamber_diam": "V1", "safety_factor": "V1",
    "max_deliquor_stations": "V1",
}

# Which calculated result each input decides.
AFFECTS = {
    "liquid_mass_flow": "chamber size, filtration stations",
    "solid_mass_flow": "chamber size, cake height, all stations",
    "liquid_density": "chamber size",
    "liquid_viscosity": "filtration stations",
    "surface_tension": "S_inf, p_th -> deliquoring stations",
    "solid_density": "cake height",
    "wash_density": "wash flow",
    "wash_viscosity": "wash and deliquoring stations",
    "alpha": "filtration, wash, deliquoring stations",
    "resist_medium": "filtration, wash, deliquoring stations",
    "porosity": "cake height, wash volume, achievable LOD",
    "sat_inf": "achievable LOD, deliquoring stations",
    "p_thresh": "deliquoring stations",
    "impurity_remaining": "wash volume, wash stations",
    "target_lod": "deliquoring stations",
    "wash_efficiency": "wash volume (dilution model assumed)",
    "wash_solubility": "yield lost in the wash",
    "csd": "alpha, S_inf, p_th estimates",
    "cycle_time": "chamber size, station count",
    "dP_filter": "filtration stations",
    "dP_wash": "wash stations",
    "dP_deliquor": "deliquoring stations",
    "max_dP": "feasibility check",
    "max_cake_height": "chamber size",
    "min_cake_height": "thin-cake warning",
    "chamber_depth": "chamber size",
    "max_chamber_diam": "parallel carousels",
    "safety_factor": "all stations",
    "max_deliquor_stations": "station count when the LOD target is slow",
}


def default_equipment() -> dict[str, Param]:
    """Placeholder equipment limits and operating choices."""
    return {
        "cycle_time": Param(300.0, "s", "assumed", "Stage (index) time T"),
        "dP_filter": Param(5e4, "Pa", "assumed", "Filtration dP"),
        "dP_wash": Param(5e4, "Pa", "assumed", "Wash dP"),
        "dP_deliquor": Param(8e4, "Pa", "assumed", "Deliquoring dP"),
        "max_dP": Param(1e5, "Pa", "assumed", "Max allowed dP"),
        "max_cake_height": Param(0.05, "m", "assumed", "Max cake height"),
        "min_cake_height": Param(0.005, "m", "assumed",
                                 "Min sensible cake height"),
        "chamber_depth": Param(0.30, "m", "assumed",
                               "Chamber depth (slurry fill)"),
        "max_chamber_diam": Param(0.60, "m", "assumed",
                                  "Max chamber diameter"),
        "safety_factor": Param(1.25, "-", "assumed",
                               "Time safety factor per duty"),
        "max_deliquor_stations": Param(3, "-", "assumed",
                                       "Max deliquoring stations"),
    }


def default_spec() -> dict[str, Param]:
    """Placeholder specs: not decided yet."""
    return {
        "target_lod": Param(0.10, "kg/kg", "missing",
                            "Target cake LOD (wet basis)"),
        "impurity_remaining": Param(0.01, "-", "missing",
                                    "Allowed mother liquor left after wash"),
        "wash_efficiency": Param("dilution", "", "assumed",
                                 "Wash mechanism",
                                 "well-mixed dilution, as the carousel"),
        "wash_solubility": Param(None, "kg/kg", "missing",
                                 "Product solubility in wash"),
    }


# ---------------------------------------------------------------- estimates
def estimate_cake_constants(x_um, number, porosity, solid_density,
                            liquid_density, surface_tension, cake_height,
                            dP_ref):
    """(alpha, S_inf, p_th) from a CSD, exactly as the carousel computes
    them when they are not given (PharmaPy CakePhysics)."""
    from types import SimpleNamespace

    from PharmaPy.CakePhysics import get_alpha, get_sat_inf
    from PharmaPy.Commons import trapezoidal_rule

    x_um = np.asarray(x_um, dtype=float)
    number = np.asarray(number, dtype=float)
    shim = SimpleNamespace(distrib=number, x_distrib=x_um,
                           getDensity=lambda: solid_density)
    alpha = get_alpha(shim, porosity=porosity, sphericity=1,
                      rho_sol=solid_density)
    x_m = x_um * 1e-6
    mom_zero = trapezoidal_rule(x_m, number)
    sat_inf = get_sat_inf(x_m, number, dP_ref, porosity, cake_height,
                          mom_zero, (surface_tension, liquid_density))
    p_local = 4.6 * (1 - porosity) * surface_tension / porosity / x_m
    p_thresh = trapezoidal_rule(x_m, p_local * number) / mom_zero
    return float(alpha), float(sat_inf), float(p_thresh)


# ---------------------------------------------------------------- sizing
def lod_from_saturation(S, eps, rho_l, rho_s):
    liquid = eps * S * rho_l
    return liquid / (liquid + (1 - eps) * rho_s)


def saturation_from_lod(lod, eps, rho_l, rho_s):
    return lod * (1 - eps) * rho_s / (eps * rho_l * (1 - lod))


def _stations(time, T, safety):
    if time is None:
        return None
    return int(math.ceil(safety * time / T - 1e-9))


def size_carousel(p: dict[str, Param], csd=None) -> dict:
    """Size a carousel. ``p`` maps input names to Params; ``csd`` is
    (x_um, number) used to estimate alpha / S_inf / p_th when their value
    is None. Returns the results and a list of warnings."""
    v = {k: prm.value for k, prm in p.items()}
    warn = []

    T = v["cycle_time"]
    eps = v["porosity"]
    rho_l, rho_s = v["liquid_density"], v["solid_density"]
    rho_w = v.get("wash_density") or rho_l
    mu, mu_w = v["liquid_viscosity"], v.get("wash_viscosity") or mu

    # ---- chamber size
    Ms = v["solid_mass_flow"] * T
    Vl = v["liquid_mass_flow"] * T / rho_l
    Vc = Ms / (rho_s * (1 - eps))
    V_slurry = Vl + Ms / rho_s
    A_cake = Vc / v["max_cake_height"]
    A_fill = V_slurry / v["chamber_depth"]
    A_total = max(A_cake, A_fill)
    governs = "cake height" if A_cake >= A_fill else "chamber fill (liquid)"
    D_total = math.sqrt(4 * A_total / math.pi)
    n_parallel = max(1, math.ceil(D_total**2 / v["max_chamber_diam"]**2))
    A = A_total / n_parallel
    D = math.sqrt(4 * A / math.pi)

    w = Ms / A_total                          # kg/m2
    Hc = Vc / A_total                         # m
    v_f = (Vl - eps * Vc) / A_total           # m3/m2
    if v_f < 0:
        warn.append("Slurry too thick: the cake is short of liquid at "
                    "once (no free filtrate).")
        v_f = 0.0
    if Hc < v["min_cake_height"]:
        warn.append(f"Thin cake: {Hc * 1e3:.2g} mm < "
                    f"{v['min_cake_height'] * 1e3:.2g} mm. Chamber size is "
                    f"set by the liquid volume ({V_slurry / Vc:.0f} m3 "
                    "slurry per m3 cake); consider thickening the feed "
                    "(settler / hydrocyclone) or a longer stage time.")

    # ---- cake constants
    alpha, sat_inf, p_th = v["alpha"], v["sat_inf"], v["p_thresh"]
    if None in (alpha, sat_inf, p_th):
        if csd is None:
            raise ValueError("alpha / sat_inf / p_thresh missing and no CSD "
                             "to estimate them from.")
        est = estimate_cake_constants(
            csd[0], csd[1], eps, rho_s, rho_l, v["surface_tension"], Hc,
            max(v["dP_filter"], v["dP_wash"], v["dP_deliquor"]))
        alpha = est[0] if alpha is None else alpha
        sat_inf = est[1] if sat_inf is None else sat_inf
        p_th = est[2] if p_th is None else p_th

    Rm = v["resist_medium"]
    R = alpha * w + Rm
    if Rm > alpha * w:
        warn.append(f"Cloth controls the flow (R_m {Rm:.2g} > alpha w "
                    f"{alpha * w:.2g} 1/m): measure R_m on the real cloth; "
                    "alpha matters little here.")

    for key in ("dP_filter", "dP_wash", "dP_deliquor"):
        if v[key] > v["max_dP"]:
            warn.append(f"{key} {v[key]:.3g} Pa exceeds max_dP "
                        f"{v['max_dP']:.3g} Pa.")

    # ---- filtration
    t_form = mu * v_f * (alpha * w / 2 + Rm) / v["dP_filter"]

    # ---- wash (dilution of the liquid held in a saturated cake)
    r = v["impurity_remaining"]
    if r is None or r >= 1:
        V_w = t_wash = 0.0
    else:
        V_w = -math.log(r) * eps * Hc                       # m3/m2
        t_wash = V_w * mu_w * R / v["dP_wash"]
    wash_flow = rho_w * V_w * A_total / T                   # kg/s, all units
    wash_ratio = rho_w * V_w * A_total / Ms if Ms > 0 else 0.0

    # ---- deliquoring
    S_t = saturation_from_lod(v["target_lod"], eps, rho_l if r is None
                              else rho_w, rho_s)
    lod_floor = lod_from_saturation(sat_inf, eps, rho_w, rho_s)
    drive = v["dP_deliquor"] - p_th
    t_deliq = None
    if S_t <= sat_inf:
        warn.append(f"Target LOD {v['target_lod']:.3g} is below what "
                    f"deliquoring can reach (S_inf {sat_inf:.3f} -> LOD "
                    f"{lod_floor:.3g}); needs a dryer or a different wash "
                    "solvent.")
    elif drive <= 0:
        warn.append(f"Deliquoring dP {v['dP_deliquor']:.3g} Pa is below the "
                    f"threshold pressure {p_th:.3g} Pa: the cake will not "
                    "drain.")
    elif S_t >= 1:
        t_deliq = 0.0
    else:
        s_red = (S_t - sat_inf) / (1 - sat_inf)
        K = drive / (mu_w * R)
        t_deliq = (eps * Hc * (1 - sat_inf) / K
                   * (s_red ** (1 - PERMEABILITY_EXPONENT) - 1)
                   / (PERMEABILITY_EXPONENT - 1))

    sf = v["safety_factor"]
    n_f = max(1, _stations(t_form, T, sf))
    n_w = _stations(t_wash, T, sf) if V_w > 0 else 0
    n_w = max(1, n_w) if V_w > 0 else 0
    n_d_target = (None if t_deliq is None
                  else max(1, _stations(t_deliq, T, sf)))
    n_max = int(v.get("max_deliquor_stations") or 10**6)
    n_d = n_d_target
    if drive > 0 and (n_d_target is None or n_d_target > n_max):
        n_d = n_max                                # best effort, flagged
    total = None if n_d is None else n_f + n_w + n_d + 1
    total_target = (None if n_d_target is None
                    else n_f + n_w + n_d_target + 1)

    # LOD reached with n deliquoring stations (time n T / safety factor).
    lod_by_stations = {}
    if drive > 0:
        K = drive / (mu_w * R)
        for n in sorted({1, 2, 3, 5, 10} | ({n_d} if n_d else set())):
            t = n * T / sf
            s_red = (1 + (PERMEABILITY_EXPONENT - 1) * K * t
                     / (eps * Hc * (1 - sat_inf))) ** (
                         -1 / (PERMEABILITY_EXPONENT - 1))
            S = sat_inf + (1 - sat_inf) * s_red
            lod_by_stations[n] = lod_from_saturation(S, eps, rho_w, rho_s)
    lod_reached = lod_by_stations.get(n_d) if n_d else None
    if n_d is not None and n_d != n_d_target:
        need = ("cannot be reached" if n_d_target is None
                else f"needs {n_d_target} stations")
        warn.append(f"TARGET LOD NOT MET: {v['target_lod']:.3g} {need} "
                    f"(floor {lod_floor:.3g}); capped at {n_d} deliquoring "
                    f"stations -> LOD {lod_reached:.3g}. Relax the target, "
                    "leave the rest to the dryer, or raise dP_deliquor.")

    if t_form < 0.2 * T and n_f == 1:
        warn.append(f"Filtration takes {t_form:.3g} s of a {T:.3g} s stage: "
                    "a shorter stage time would shrink the chambers.")

    return {
        "T": T, "A_total": A_total, "A": A, "D": D, "D_total": D_total,
        "n_parallel": n_parallel, "governs": governs,
        "solids_per_charge": Ms / n_parallel,
        "slurry_per_charge": V_slurry / n_parallel,
        "cake_height": Hc, "cake_loading": w,
        "fill_height": V_slurry / A_total,
        "alpha": alpha, "sat_inf": sat_inf, "p_thresh": p_th,
        "lod_floor": lod_floor,
        "t_form": t_form, "t_wash": t_wash, "t_deliq": t_deliq,
        "n_filter": n_f, "n_wash": n_w, "n_deliq": n_d, "chambers": total,
        "n_deliq_target": n_d_target, "chambers_target": total_target,
        "lod_reached": lod_reached,
        "wash_flow": wash_flow, "wash_ratio": wash_ratio,
        "lod_by_stations": lod_by_stations,
        "warnings": warn,
    }


def stations_for(result: dict) -> list[tuple]:
    """The recommended station list as (name, kind) pairs."""
    out = [(f"filter {i + 1}", "filter") for i in range(result["n_filter"])]
    out += [(f"wash {i + 1}", "wash") for i in range(result["n_wash"])]
    out += [(f"deliquor {i + 1}", "deliquor")
            for i in range(result["n_deliq"] or 0)]
    out.append(("discharge", "discharge"))
    return out


def fill_estimates(p, alpha, sat_inf, p_thresh):
    """A copy of ``p`` with the estimated cake constants filled in, for
    display."""
    q = dict(p)
    for key, value in (("alpha", alpha), ("sat_inf", sat_inf),
                       ("p_thresh", p_thresh)):
        if q[key].value is None:
            q[key] = replace(q[key], value=value)
    return q


# ---------------------------------------------------------------- reporting
def _fmt(value, unit):
    if value is None:
        return "-"
    if isinstance(value, str):
        return value
    return f"{value:.4g} {unit}"


def print_checklist(title: str, p: dict[str, Param]) -> list[str]:
    """Print every input with its status. Returns the names needing data."""
    print(f"\nDATA CHECKLIST - {title}")
    print(f"  {'':3} {'input':<36}{'value':>22}   {'status':<9} source")
    need = []
    for name, prm in p.items():
        status, text = SOURCES[prm.source]
        box = "[ ]" if prm.needs_data else "[x]"
        if prm.needs_data:
            need.append(name)
        source = text + (f"; {prm.note}" if prm.note else "")
        print(f"  {box} {prm.label:<36}{_fmt(prm.value, prm.unit):>22}   "
              f"{status:<9} {source}")
    return need


def print_missing(title: str, p: dict[str, Param]):
    """What is still missing, grouped by the experiment that supplies it."""
    groups: dict[str, list[str]] = {}
    for name, prm in p.items():
        if prm.needs_data:
            groups.setdefault(EXPERIMENT_OF.get(name, "?"), []).append(name)
    if not groups:
        print(f"\nSTILL MISSING - {title}: nothing; every input is backed.")
        return
    print(f"\nSTILL MISSING - {title}  ({sum(map(len, groups.values()))} "
          f"inputs, {len(groups)} experiments / decisions)")
    for key in sorted(groups):
        head, how = EXPERIMENTS[key]
        print(f"\n  {key}  {head}")
        for name in groups[key]:
            prm = p[name]
            print(f"      - {prm.label} [{SOURCES[prm.source][0]}]"
                  f" -> decides: {AFFECTS.get(name, '?')}")
        for line in _wrap(how, 70):
            print(f"        {line}")


def _wrap(text, width):
    import textwrap
    return textwrap.wrap(text, width)


def print_sizing(title: str, res: dict):
    print(f"\nSIZING - {title}")
    print(f"  Stage time T              {res['T']:.4g} s")
    print(f"  Chamber diameter          {res['D']:.3g} m  (area "
          f"{res['A']:.3g} m2; set by {res['governs']})")
    if res["n_parallel"] > 1:
        print(f"  Parallel carousels        {res['n_parallel']} (one would "
              f"need D = {res['D_total']:.3g} m)")
    print(f"  Per charge                {res['solids_per_charge']:.4g} kg "
          f"solids in {res['slurry_per_charge'] * 1e3:.4g} L slurry")
    print(f"  Slurry fill / cake height {res['fill_height'] * 1e3:.4g} mm / "
          f"{res['cake_height'] * 1e3:.3g} mm  (loading "
          f"{res['cake_loading']:.3g} kg/m2)")
    print(f"  Cake constants            alpha {res['alpha']:.3g} m/kg, "
          f"S_inf {res['sat_inf']:.3f} (LOD floor {res['lod_floor']:.3g}), "
          f"p_th {res['p_thresh']:.3g} Pa")
    td = "-" if res["t_deliq"] is None else f"{res['t_deliq']:.3g} s"
    print(f"  Duty times                filter {res['t_form']:.3g} s, wash "
          f"{res['t_wash']:.3g} s, deliquor {td}")
    nd = "?" if res["n_deliq"] is None else res["n_deliq"]
    print(f"  Stations                  {res['n_filter']} filter + "
          f"{res['n_wash']} wash + {nd} deliquor + 1 discharge")
    total = "not feasible" if res["chambers"] is None else res["chambers"]
    print(f"  => CHAMBERS PER CAROUSEL  {total}")
    if res["lod_reached"] is not None:
        print(f"  Cake LOD reached          {res['lod_reached']:.3f}")
    if res["chambers_target"] != res["chambers"]:
        tgt = ("not reachable" if res["chambers_target"] is None
               else res["chambers_target"])
        print(f"  Chambers for the LOD target  {tgt}")
    print(f"  Wash flow                 {res['wash_flow'] * 1e3:.4g} g/s "
          f"(wash ratio {res['wash_ratio']:.3g} kg / kg solids)")
    if res["lod_by_stations"]:
        print("  LOD by deliquoring stations  " + ", ".join(
            f"{n}: {lod:.3f}" for n, lod in res["lod_by_stations"].items())
            + f"  (floor {res['lod_floor']:.3f})")
    for w in res["warnings"]:
        print(f"  ! {w}")


def _cell(r):
    """'chambers / D [m] / LOD' for a sizing result ('*' = LOD target
    missed)."""
    n = "-" if r["chambers"] is None else str(r["chambers"])
    par = f"x{r['n_parallel']}" if r["n_parallel"] > 1 else ""
    lod = "-" if r["lod_reached"] is None else f"{r['lod_reached']:.3f}"
    miss = "*" if r["chambers_target"] != r["chambers"] else ""
    return f"{n} / {r['D']:.2f}{par} / {lod}{miss}"


def sweep(p, csd, cycle_times=(60, 120, 300, 600, 900),
          pressures=(3e4, 5e4, 1e5)):
    """Chambers, chamber diameter and LOD over stage time and dP."""
    print("\n  Sweep: chambers / chamber diameter [m] / cake LOD  "
          "(dP on every duty; * = LOD target missed)")
    print("  " + f"{'T [s]':>8}" + "".join(
        f"{'dP %g bar' % (dp / 1e5):>24}" for dp in pressures))
    for T in cycle_times:
        row = f"  {T:>8g}"
        for dp in pressures:
            q = dict(p)
            q["cycle_time"] = replace(p["cycle_time"], value=float(T))
            for key in ("dP_filter", "dP_wash", "dP_deliquor"):
                q[key] = replace(p[key], value=dp)
            row += f"{_cell(size_carousel(q, csd)):>24}"
        print(row)


def what_if(p, csd, base):
    """How the answer moves if an unmeasured cake constant is off."""
    cases = []
    alpha0, Rm0 = base["alpha"], p["resist_medium"].value
    for label, key, val in (
            ("alpha x10", "alpha", alpha0 * 10),
            ("alpha x100", "alpha", alpha0 * 100),
            ("R_m x10", "resist_medium", Rm0 * 10),
            ("porosity 0.3", "porosity", 0.3),
            ("porosity 0.5", "porosity", 0.5),
            ("S_inf +0.1", "sat_inf", min(base["sat_inf"] + 0.1, 0.95)),
            ("impurity 1e-3", "impurity_remaining", 1e-3)):
        if p[key].source not in NEEDS_DATA:
            continue
        q = dict(p)
        q[key] = replace(p[key], value=val)
        if key != "alpha":
            q["alpha"] = replace(p["alpha"], value=alpha0
                                 if p["alpha"].value is None
                                 else p["alpha"].value)
        cases.append((label, size_carousel(q, csd)))
    if not cases:
        return
    print("\n  What if an unmeasured input is off (chambers = filter + wash "
          "+ deliquor + 1):")
    for label, r in cases:
        nd = "?" if r["n_deliq"] is None else r["n_deliq"]
        tot = "infeasible" if r["chambers"] is None else r["chambers"]
        lod = ("" if r["lod_reached"] is None
               else f"  (LOD {r['lod_reached']:.3f}"
               + ("*" if r["chambers_target"] != r["chambers"] else "")
               + ")")
        print(f"    {label:<16} {r['n_filter']} + {r['n_wash']} + {nd} + 1"
              f" = {tot}{lod}")


# ---------------------------------------------------------------- trains
def load_train(name: str):
    """Import a train script (W01R / W01H) from its folder."""
    folder = PROJECT / name
    sys.path.insert(0, str(folder))
    try:
        module = __import__(name)
    finally:
        sys.path.remove(str(folder))
    return module


def size_train(name: str, verify: bool = False):
    train = load_train(name)
    p = train.sizing_inputs()
    csd = train.sizing_csd()
    title = f"{name}  ({train.DESCRIPTION})"

    res = size_carousel(p, csd)
    print("=" * 78)
    print(title)
    print("=" * 78)
    print_sizing(name, res)
    sweep(p, csd)
    what_if(p, csd, res)
    p = fill_estimates(p, res["alpha"], res["sat_inf"], res["p_thresh"])
    print_checklist(name, p)
    print_missing(name, p)

    if verify:
        if res["chambers"] is None:
            print(f"\nVERIFY - {name}: skipped, sizing not feasible.")
        else:
            print(f"\nVERIFY - {name}: simulating the recommended carousel")
            train.verify_sizing(res)
    return res


def main(argv):
    verify = "--verify" in argv
    names = [a for a in argv if not a.startswith("--")] or ["W01R", "W01H"]
    for name in names:
        size_train(name, verify)


if __name__ == "__main__":
    main(sys.argv[1:])
