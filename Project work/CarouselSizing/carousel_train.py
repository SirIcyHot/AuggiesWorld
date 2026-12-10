"""Shared plumbing for the carousel filter trains (W01R, W01H).

Each W01 script holds its own design feed and settings; this module turns
them into a ``CarouselFilter`` (``CustomUnitOps/CarouselFilter_Refactored``),
runs it to periodic steady state, and reports the steady-state cake, the
two filtrates and the balances.

The carousel carries one solid phase, so a feed with crystals of several
species (D01R's D, E and J) travels as one mixed population, exactly as in
F01R: number flows add cell by cell, the composition is each species'
share of the crystal mass, and the density is total mass / total volume.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent           # Project work/CarouselSizing
ROOT = HERE.parents[1]                           # AuggiesWorld
CUSTOM = ROOT / "CustomUnitOps"
DB_PATH = ROOT / "compounddatabase" / "compound_databaseActual.json"

for path in (str(CUSTOM), str(HERE)):
    if path not in sys.path:
        sys.path.insert(0, path)

from PharmaPy.Mechanisms import OneDFVMMechanism  # noqa: E402
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase  # noqa: E402
from PharmaPy.Streams_Refactored import LiquidStream  # noqa: E402
from PharmaPy.ThermoModule import ParseDatabase  # noqa: E402

import design_feed  # noqa: E402
from CarouselFilter_Refactored import (CarouselFilter, SlurryFlow,  # noqa: E402
                                       Station, stream_from_flow)
from carousel_sizing import Param, stations_for  # noqa: E402,F401


def species_names(database_path=DB_PATH):
    return tuple(ParseDatabase(str(database_path),
                               to_arrays=False)["name_species"])


def feed_flow(design, solvent, grid, kv=1.0, species=None,
              database_path=DB_PATH) -> SlurryFlow:
    """A design feed as the carousel's SlurryFlow (one mixed solid)."""
    flow = design_feed.slurry_flow(design, database_path,
                                   species_names(database_path), solvent,
                                   grid, kv, species)
    return SlurryFlow(
        path_thermo=flow.path_thermo, name_species=list(flow.name_species),
        temp=flow.temp, liquid_mass_j=flow.liquid_mass_j,
        name_solv=flow.name_solv, x_grid=flow.x_grid,
        crystal_flow=flow.crystal_flow, solid_mass_frac=flow.solid_mass_frac,
        solid_density=flow.solid_density, kv=flow.kv,
        target_components=flow.target_components,
        solvent_name=flow.solvent_name)


def liquid_properties(flow: SlurryFlow, solvent=None, temp=None):
    """(density, viscosity, surface tension) of a liquid as PharmaPy
    computes them. With ``solvent`` given: that pure liquid instead."""
    names = list(flow.name_species)
    if solvent is None:
        frac = flow.liquid_mass_j / flow.liquid_mass_flow
        name_solv = flow.name_solv
    else:
        frac = np.zeros(len(names))
        frac[names.index(solvent)] = 1.0
        name_solv = solvent
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        liquid = LiquidPhase(flow.path_thermo, mass=1.0, mass_frac=frac,
                             temp=flow.temp if temp is None else temp,
                             name_solv=name_solv, verbose=False)
        return (float(np.mean(liquid.getDensity())),
                float(np.mean(liquid.getViscosityMix())),
                float(np.mean(liquid.getSurfTension())))


def build_stations(kinds, dP):
    """Stations from (name, kind) pairs; ``dP`` maps kind -> pressure drop."""
    return [Station(name, dP.get(kind, 0.0), wash=(kind == "wash"))
            for name, kind in kinds]


def build_carousel(flow: SlurryFlow, stations, chamber_diam, cycle_time,
                   wash_solvent=None, wash_flow=0.0, wash_temp=None,
                   **filter_kwargs) -> CarouselFilter:
    carousel = CarouselFilter(stations=stations, chamber_diam=chamber_diam,
                              cycle_time=cycle_time, **filter_kwargs)

    names = list(flow.name_species)
    frac = flow.liquid_mass_j / flow.liquid_mass_flow
    liquid = LiquidPhase(flow.path_thermo, mass=1.0, mass_frac=frac,
                         temp=flow.temp, name_solv=flow.name_solv,
                         verbose=False)
    solid = SolidPhase(flow.path_thermo, mass=0,
                       mass_frac=flow.solid_mass_frac, temp=flow.temp,
                       verbose=False)
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components=list(flow.target_components),
        solvent_name=flow.solvent_name, x_grid=flow.x_grid,
        distrib_init=np.zeros_like(flow.x_grid),
        density=flow.solid_density, kv=flow.kv)

    carousel.Phases = [liquid, solid]
    carousel.Inlet = stream_from_flow(flow)

    if wash_solvent is not None and wash_flow > 0:
        wash_frac = np.zeros(len(names))
        wash_frac[names.index(wash_solvent)] = 1.0
        carousel.WashInlet = LiquidStream(
            flow.path_thermo, mass_flow=wash_flow, mass_frac=wash_frac,
            temp=flow.temp if wash_temp is None else wash_temp,
            name_solv=wash_solvent, verbose=False)
    return carousel


def run_to_steady_state(carousel: CarouselFilter, extra_cycles=3,
                        points_per_cycle=40):
    """Run (stations + 1 + extra) cycles: the buffer cycle, one cycle per
    station for the first charge to come out, then a few at steady state."""
    cycles = carousel.num_stations + 1 + extra_cycles
    end = cycles * carousel.cycle_time
    grid = np.linspace(0, end, cycles * points_per_cycle + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        carousel.solve_unit(time_grid=grid, verbose=False)
    return carousel


# ---------------------------------------------------------------- reporting
def _last_cycle_mean(carousel, name):
    res = carousel.result
    t = np.asarray(res.time)
    y = np.asarray(getattr(res, name))
    T = carousel.cycle_time
    mask = t >= t[-1] - T - 1e-9
    tm, ym = t[mask], y[mask]
    if ym.ndim == 1:
        return float(np.trapezoid(ym, tm) / (tm[-1] - tm[0]))
    return np.trapezoid(ym, tm, axis=0) / (tm[-1] - tm[0])


def steady_state(carousel: CarouselFilter, flow: SlurryFlow,
                 impurities) -> dict:
    """The last discharged cake and the last cycle's filtrates."""
    names = list(flow.name_species)
    idx = [names.index(n) for n in impurities]
    cake = carousel.cake
    last = carousel.cycle_log[-1]
    liquid = np.asarray(last["discharged_liquid"])
    solids = float(cake.solids_per_area(last["discharged_crystals"]))
    lod = liquid.sum() / (liquid.sum() + solids)

    feed_frac = flow.liquid_mass_j / flow.liquid_mass_flow
    cake_frac = liquid / max(liquid.sum(), 1e-30)
    remaining = (cake_frac[idx].sum() / feed_frac[idx].sum()
                 if feed_frac[idx].sum() > 0 else 0.0)

    receivers = {}
    for name in carousel.receiver_names:
        mass = _last_cycle_mean(carousel, name + "_mass_flow")
        frac = _last_cycle_mean(carousel, name + "_mass_frac")
        receivers[name] = (mass, frac)

    return {"solids": solids, "liquid": liquid, "lod": lod,
            "cake_frac": cake_frac, "remaining": remaining,
            "receivers": receivers, "constants": last["charge_constants"],
            "solids_expected": flow.solid_mass_flow * carousel.cycle_time}


def station_summary(names):
    """'filter 1, wash 1-2, deliquor 1-3, discharge'."""
    groups = {}
    for name in names:
        kind, _, num = name.rpartition(" ")
        if num.isdigit():
            groups.setdefault(kind, []).append(int(num))
        else:
            groups.setdefault(name, [])
    parts = []
    for kind, nums in groups.items():
        if not nums:
            parts.append(kind)
        elif len(nums) == 1:
            parts.append(f"{kind} {nums[0]}")
        else:
            parts.append(f"{kind} {min(nums)}-{max(nums)}")
    return ", ".join(parts)


def balances(carousel: CarouselFilter, flow: SlurryFlow) -> tuple:
    """Relative liquid and crystal balance errors over the whole run."""
    inv = carousel.inventory()
    end = float(np.asarray(carousel.result.time)[-1])
    fed = flow.liquid_mass_j * end + inv["wash_used"]
    held = (inv["buffer_liquid"] + inv["chamber_liquid"]
            + inv["discharged_liquid"] + inv["filtrate_liquid"])
    liquid_err = abs(held.sum() - fed.sum()) / fed.sum()
    n_fed = flow.crystal_flow * end
    n_held = (inv["buffer_crystals"] + inv["chamber_crystals"]
              + inv["discharged_crystals"])
    crystal_err = abs(n_held.sum() - n_fed.sum()) / n_fed.sum()
    return liquid_err, crystal_err, inv


def print_report(title, carousel, flow, impurities, wash_solvent,
                 wash_flow):
    ss = steady_state(carousel, flow, impurities)
    liq_err, cry_err, inv = balances(carousel, flow)
    names = list(flow.name_species)
    T = carousel.cycle_time

    print(f"\n{title}")
    print(f"  Feed       {flow.liquid_mass_flow * 1e3:.4g} g/s liquid + "
          f"{flow.solid_mass_flow * 1e3:.4g} g/s crystals at "
          f"{flow.temp:.2f} K ({flow.solid_mass_flow / (flow.solid_mass_flow + flow.liquid_mass_flow):.2%} solids)")
    print(f"  Carousel   {carousel.num_stations} chambers "
          f"({station_summary(carousel.station_names)}), D = "
          f"{carousel.chamber_diam:.3g} m, T = {T:.4g} s")
    wash = (f"{wash_flow * 1e3:.4g} g/s {wash_solvent}" if wash_flow
            else "none")
    print(f"  Wash       {wash} (used {inv['wash_used'].sum():.4g} kg over "
          f"the run)")
    a, s, p = ss["constants"]
    print(f"  Cake law   alpha {a:.3g} m/kg, S_inf {s:.3f}, p_th {p:.3g} Pa "
          "(per charge, from its CSD unless given)")

    print("\n  Steady-state discharge (one cake per stage)")
    print(f"    solids {ss['solids']:.4g} kg (feed per stage "
          f"{ss['solids_expected']:.4g} kg), LOD {ss['lod']:.3f}, "
          f"mother liquor left {ss['remaining']:.3g} "
          f"(of {'+'.join(impurities)})")
    top = np.argsort(ss["cake_frac"])[::-1][:5]
    print("    cake liquid  " + ", ".join(
        f"{names[j]} {ss['cake_frac'][j]:.3g}" for j in top
        if ss["cake_frac"][j] > 1e-6))

    print("\n  Filtrates (mean over the last stage)")
    for name, (mass, frac) in ss["receivers"].items():
        top = np.argsort(frac)[::-1][:4]
        comp = ", ".join(f"{names[j]} {frac[j]:.3g}" for j in top
                         if frac[j] > 1e-6)
        print(f"    {name:<14} {mass * 1e3:9.4g} g/s   {comp}")

    print(f"\n  Balances over the run: liquid {liq_err:.1e}, crystals "
          f"{cry_err:.1e} (relative)")
    return ss


# ---------------------------------------------------------------- train glue
def standard_inputs(flow, feed_note, wash_solvent, wash_temp, cake,
                    equipment=None, spec=None) -> dict:
    """The sizing inputs of a train: feed and properties from the design
    feed and the database, cake constants from ``cake`` (Params), then the
    equipment and spec placeholders with any overrides."""
    from dataclasses import replace

    from carousel_sizing import default_equipment, default_spec

    rho_l, mu, sigma = liquid_properties(flow)
    rho_w, mu_w, _ = liquid_properties(flow, solvent=wash_solvent,
                                       temp=wash_temp)
    p = {
        "liquid_mass_flow": Param(flow.liquid_mass_flow, "kg/s",
                                  "simulated", "Slurry liquid flow",
                                  feed_note),
        "solid_mass_flow": Param(flow.solid_mass_flow, "kg/s", "simulated",
                                 "Slurry crystal flow", feed_note),
        "csd": Param("design_feed_csd.json", "", "simulated",
                     "Crystal size distribution", feed_note),
        "liquid_density": Param(rho_l, "kg/m3", "database",
                                "Mother liquor density",
                                f"mix at {flow.temp:.1f} K"),
        "liquid_viscosity": Param(mu, "Pa s", "database",
                                  "Mother liquor viscosity",
                                  f"mix at {flow.temp:.1f} K"),
        "surface_tension": Param(sigma, "N/m", "assumed",
                                 "Mother liquor surface tension",
                                 "PharmaPy default; not in database"),
        "solid_density": Param(flow.solid_density, "kg/m3", "database",
                               "Crystal density"),
        "wash_density": Param(rho_w, "kg/m3", "database",
                              f"Wash ({wash_solvent}) density"),
        "wash_viscosity": Param(mu_w, "Pa s", "database",
                                f"Wash ({wash_solvent}) viscosity",
                                f"at {wash_temp:.1f} K"),
    }
    p.update(cake)
    eq = default_equipment()
    for key, value in (equipment or {}).items():
        eq[key] = value if isinstance(value, Param) else replace(
            eq[key], value=value)
    sp = default_spec()
    for key, value in (spec or {}).items():
        sp[key] = value if isinstance(value, Param) else replace(
            sp[key], value=value)
    p.update(eq)
    p.update(sp)
    return p


def sizing_csd(flow):
    """(x_um, number flow) of the feed, for the cake-constant estimates."""
    return flow.x_grid, flow.crystal_flow


def end_of_stage_saturation(carousel) -> np.ndarray:
    """Saturation of every station just before the last index."""
    res = carousel.result
    t = np.asarray(res.time)
    sat = np.asarray(res.saturation)
    T = carousel.cycle_time
    k = np.searchsorted(t, (np.floor(t[-1] / T + 1e-9)) * T - 1e-6) - 1
    return sat[max(k, 0)]


def verify(module, res, p):
    """Simulate the carousel ``res`` recommends and compare with targets."""
    kinds = stations_for(res)
    dP = {"filter": p["dP_filter"].value, "wash": p["dP_wash"].value,
          "deliquor": p["dP_deliquor"].value}
    wash_flow = res["wash_flow"] / res["n_parallel"]
    flow = module.design_flow()
    carousel = module.build(stations=build_stations(kinds, dP),
                            chamber_diam=res["D"], cycle_time=res["T"],
                            wash_flow=wash_flow, flow=flow)
    run_to_steady_state(carousel)
    ss = print_report(f"{module.NAME} at the recommended size", carousel,
                      flow, module.IMPURITIES, module.WASH_SOLVENT,
                      wash_flow)
    sat = end_of_stage_saturation(carousel)
    print("\n  Saturation at the end of a stage, by station: "
          + ", ".join(f"{n} {s:.2f}"
                      for n, s in zip(carousel.station_names, sat)))
    target_lod = p["target_lod"].value
    if res.get("lod_reached") is not None:
        print(f"  Calculator predicted LOD {res['lod_reached']:.3f}; "
              f"simulated {ss['lod']:.3f}")
    target_rem = p["impurity_remaining"].value
    ok_filter = sat[res["n_filter"] - 1] <= 1.0
    print(f"  Check: last filter station drained (S <= 1)   "
          f"{'yes' if ok_filter else 'NO'}")
    print(f"  Check: LOD {ss['lod']:.3f} <= target {target_lod:.3f}        "
          f"{'yes' if ss['lod'] <= target_lod * 1.05 else 'NO'}")
    print(f"  Check: mother liquor left {ss['remaining']:.3g} <= "
          f"{target_rem:.3g}   "
          f"{'yes' if ss['remaining'] <= target_rem * 1.05 else 'NO'}")
    return carousel, ss


def save_plot(carousel, path):
    import matplotlib
    matplotlib.use("Agg")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = carousel.plot_profiles(figsize=(13, 3.8))
    fig.savefig(path, dpi=130)
    return path
