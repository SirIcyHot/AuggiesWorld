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

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

HERE = Path(__file__).resolve().parent           # Project work/CarouselSizing
ROOT = HERE.parents[1]                           # JaxSandbox
# The sandbox keeps its own compound database, but no longer its own
# copy of CustomUnitOps: the unit ops come from the real tree above it.
CUSTOM = ROOT.parent / "CustomUnitOps"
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


def build_stations(kinds, dP, gas_temp=None):
    """Stations from (name, kind) pairs; ``dP`` maps kind -> pressure drop;
    kind 'dry' blows gas at ``gas_temp`` [K]."""
    return [Station(name, dP.get(kind, 0.0), wash=(kind == "wash"),
                    drying=(kind == "dry"),
                    gas_temp=gas_temp if kind == "dry" else None)
            for name, kind in kinds]


def drying_properties(flow, wash_solvent, database_path=DB_PATH):
    """Wash-solvent Antoine constants, molar mass [kg/mol] and liquid cp,
    the crystals' cp [J/(kg K)], at the feed temperature; and the feed's
    Sauter diameter [m]."""
    import json

    with open(database_path) as handle:
        db = json.load(handle)
    T = flow.temp

    def cp(entry, key):
        poly = np.atleast_1d(db[entry][key])
        return float(np.dot(poly, T ** np.arange(len(poly)))
                     / db[entry]["mw"] * 1000)

    names = list(flow.name_species)
    solid_cp = sum(frac * cp(name, "cp_solid")
                   for name, frac in zip(names, flow.solid_mass_frac)
                   if frac > 0)
    n, x, dx = flow.crystal_flow, flow.x_grid, flow.dx
    d32 = float(np.sum(n * x**3 * dx) / np.sum(n * x**2 * dx)) * 1e-6
    return {"wash_antoine": tuple(db[wash_solvent]["p_vap"]),
            "wash_mw": db[wash_solvent]["mw"] / 1000.0,
            "wash_cp": cp(wash_solvent, "cp_liq"),
            "solid_cp": solid_cp, "d32": d32}


# 1D cakes (axial_cells) solve on SUNDIALS CVode with a dense linear solver
# and the carousel's exact Jacobian (CarouselCVode). The saturated layers at
# the cloth are very stiff: with a finite-difference Jacobian the layer
# composition drifts in the wash chamber and the solver crawls or fails from
# ~10 layers on. Lumped cakes keep the default (scipy) solver.
CVODE_OPTIONS = {"maxh": 60.0, "rtol": 1e-6, "atol": 1e-9, "verbosity": 50}


def build_carousel(flow: SlurryFlow, stations, chamber_diam, cycle_time,
                   wash_solvent=None, wash_flow=0.0, wash_temp=None,
                   **filter_kwargs) -> CarouselFilter:
    if (filter_kwargs.get("axial_cells") is not None
            and filter_kwargs.get("integrator") is None):
        from CarouselFilter_Refactored import CarouselCVode
        filter_kwargs["integrator"] = CarouselCVode(
            options=dict(CVODE_OPTIONS))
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
    # Clipped at 0: a dried cake's trace species sit at solver tolerance.
    liquid = np.maximum(np.asarray(last["discharged_liquid"]), 0.0)
    solids = float(cake.solids_per_area(last["discharged_crystals"]))
    lod = liquid.sum() / (liquid.sum() + solids)

    # Impurity mass left, as a fraction of what a saturated cake of mother
    # liquor holds (the sizing's definition; also right for a dried cake).
    feed_frac = flow.liquid_mass_j / flow.liquid_mass_flow
    cake_frac = liquid / max(liquid.sum(), 1e-30)
    eps = carousel.porosity
    pores = solids / (cake.rho_solid * (1 - eps)) * eps
    held = pores * cake.rho_liquid * feed_frac[idx].sum()
    remaining = float(liquid[idx].sum() / held) if held > 0 else 0.0

    receivers = {}
    for name in carousel.receiver_names:
        mass = _last_cycle_mean(carousel, name + "_mass_flow")
        frac = _last_cycle_mean(carousel, name + "_mass_frac")
        receivers[name] = (mass, frac)

    return {"solids": solids, "liquid": liquid, "lod": lod,
            "temp": last.get("discharged_temp", flow.temp),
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
            + inv["discharged_liquid"] + inv["filtrate_liquid"]
            + inv["evaporated"])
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
    if carousel.vapour_index is not None:
        gas = carousel.result.drying_gas_flow
        print(f"  Drying     gas {', '.join(sorted({f'{st.gas_temp:.1f} K' for st in carousel.stations if st.drying}))}, "
              f"up to {np.max(gas) * 1e3:.3g} g/s; evaporated "
              f"{inv['evaporated'].sum():.4g} kg over the run")

    print("\n  Steady-state discharge (one cake per stage)")
    print(f"    temperature {ss['temp']:.1f} K")
    print(f"    solids {ss['solids']:.4g} kg (feed per stage "
          f"{ss['solids_expected']:.4g} kg), LOD {ss['lod']:.3g}, "
          f"impurities left {ss['remaining']:.3g} "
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
        "feed_temp": Param(flow.temp, "K", "simulated", "Feed temperature",
                           feed_note),
    }
    dry = drying_properties(flow, wash_solvent)
    p.update({
        "wash_antoine": Param(dry["wash_antoine"], "", "database",
                              f"Wash ({wash_solvent}) Antoine A, B, C",
                              "log10 p[Pa] = A - B/(T + C); dH_vap from it"),
        "wash_mw": Param(dry["wash_mw"], "kg/mol", "database",
                         f"Wash ({wash_solvent}) molar mass"),
        "wash_cp": Param(dry["wash_cp"], "J/(kg K)", "database",
                         f"Wash ({wash_solvent}) liquid cp"),
        "solid_cp": Param(dry["solid_cp"], "J/(kg K)", "database",
                          "Crystal cp"),
        "d32": Param(dry["d32"], "m", "simulated", "Crystal Sauter diameter",
                     "from the design CSD"),
    })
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
    p["wash_solvent"] = Param(wash_solvent, "", "spec", "Wash solvent")
    res_sp = p["residual_species"].value
    names = list(flow.name_species)
    frac = (float(flow.liquid_mass_j[names.index(res_sp)]
                  / flow.liquid_mass_flow) if res_sp in names else 0.0)
    p["residual_feed_frac"] = Param(frac, "kg/kg", "simulated",
                                    f"{res_sp} in the mother liquor",
                                    feed_note)
    return p


def residual_left(ss, flow, p):
    """Residual species in the discharged cake as a fraction of what a
    saturated cake of mother liquor holds (the sizing definition)."""
    names = list(flow.name_species)
    sp = p["residual_species"].value
    if sp not in names:
        return None
    eps = p["porosity"].value
    pores = ss["solids"] / (p["solid_density"].value * (1 - eps)) * eps
    held = pores * p["liquid_density"].value * p["residual_feed_frac"].value
    return float(ss["liquid"][names.index(sp)] / held) if held > 0 else None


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
          "deliquor": p["dP_deliquor"].value, "dry": p["dP_dry"].value}
    wash_flow = res["wash_flow"] / res["n_parallel"]
    flow = module.design_flow()
    carousel = module.build(stations=build_stations(kinds, dP,
                                                    p["gas_temp"].value),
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
        print(f"  Calculator predicted LOD {res['lod_reached']:.3g}; "
              f"simulated {ss['lod']:.3g}")
    target_rem = p["impurity_remaining"].value
    ok_filter = sat[res["n_filter"] - 1] <= 1.0
    print(f"  Check: last filter station drained (S <= 1)   "
          f"{'yes' if ok_filter else 'NO'}")
    lod_ok = "yes" if ss["lod"] <= target_lod * 1.05 else "NO"
    if not p["size_to_lod"].value:
        lod_ok += " (advisory)"
    print(f"  Check: LOD {ss['lod']:.3g} <= suggested {target_lod:.3g}   "
          f"{lod_ok}")
    print(f"  Check: other impurities left {ss['remaining']:.3g} <= "
          f"{target_rem:.3g}   "
          f"{'yes' if ss['remaining'] <= target_rem * 1.05 else 'NO'}")
    left = residual_left(ss, flow, p)
    if left is not None:
        target = p["residual_fraction"].value
        print(f"  Check: {p['residual_species'].value} left {left:.3g} <= "
              f"{target:.3g} ({res.get('residual_by')})   "
              f"{'yes' if left <= target * 1.05 else 'NO'}")
    return carousel, ss


def save_plot(carousel, path):
    import matplotlib
    matplotlib.use("Agg")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = carousel.plot_profiles(figsize=(13, 3.8))
    fig.savefig(path, dpi=130)
    return path
