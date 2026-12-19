"""Design feeds: a fixed inlet stream for a unit op run on its own.

A unit script fed by another unit does not run that unit to get its feed.
It carries a ``DESIGN_FEED`` instead, a plain dictionary::

    DESIGN_FEED = {
        "temp": 281.12,                                   # K
        "liquid": {"A": 1.44e-4, "B": 8.46e-4, ...},      # kg/s per species
        "crystals": {"F": (3.6e-4, 1500.0, 400.0)},       # kg/s, mean, std [um]
    }

Each crystal entry is a mass flow, with its mass-weighted mean and standard
deviation of crystal size [um] as a summary. The size distribution itself
comes from ``design["csd"]`` when the unit supplies one: the shape of the
real inlet's mass distribution, ``{species: {"x_um": [...], "mass_per_um":
[...]}}``, which ``load_csd`` reads from the unit's ``design_feed_csd.json``.
The shape is interpolated onto the unit's own grid and scaled to the stated
mass flow. A species with no stored shape gets a lognormal with the stated
mean and std.

Real shapes, because no two-number shape stands in for a nucleated
population. A Gaussian as wide as these leaves mass at ~1 um, a huge count
of fines (a dissolver's crystal and liquid balances then disagree by up to
90 %); a lognormal has no fines, and D01R, given no seed surface, nucleates
so hard that its solver crawls (300 s of simulation not done in 400 s).

The helpers here turn a design feed into the streams PharmaPy and
``continuous_filter`` use:

- ``slurry_flow``: one ``SlurryFlow`` with a single (possibly mixed) solid,
  the form ``ContinuousFilter`` takes and ``stream_from_flow`` turns into a
  vessel feed.
- ``slurry_stream``: a ``MixedStream`` with one solid per species, for a
  vessel that holds one solid phase per species (D01R, CR02R).

Both conserve the stated mass flows exactly on the grid they are given.
"""

from __future__ import annotations

import json

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

from PharmaPy.Mechanisms import OneDFVMMechanism
from PharmaPy.MixedPhases_Refactored import MixedStream
from PharmaPy.Phases_Refactored import SolidPhase
from PharmaPy.Streams_Refactored import LiquidStream

from continuous_filter import SlurryFlow


def solid_densities(path_thermo, species) -> dict[str, float]:
    """Crystal density of each species [kg/m3], from the database."""
    with open(path_thermo) as handle:
        database = json.load(handle)
    return {name: float(database[name]["rho_solid"]) for name in species}


def lognormal_number_flow(grid, mass_flow, density, kv, mean, std):
    """Crystal number flow [#/(um s)] carrying ``mass_flow`` [kg/s] with a
    lognormal mass distribution of mass-weighted ``mean`` and ``std`` [um],
    on the finite-volume cells of ``grid``. The fallback for a species with
    no stored shape (see the module docstring)."""
    grid = np.asarray(grid, dtype=float)
    dx = OneDFVMMechanism._cell_widths(grid)
    s2 = np.log(1.0 + (std / mean) ** 2)
    mu = np.log(mean) - 0.5 * s2
    mass_shape = np.exp(-(np.log(grid) - mu) ** 2 / (2.0 * s2)) / grid
    number_shape = mass_shape / grid**3
    # The lognormal's upper tail is long. PharmaPy's top boundary copies the
    # last cell into a ghost cell, so in a dissolving vessel any crystals
    # there flow in from beyond the grid (D03R dissolved 102 % of its feed).
    # Cut at mean + 6 std (under 0.1 % of the mass) and keep the last cell
    # empty.
    number_shape = np.where(grid > mean + 6.0 * std, 0.0, number_shape)
    number_shape[-1] = 0.0
    mass_per_shape = density * kv * 1e-18 * np.sum(number_shape * grid**3 * dx)
    if mass_flow <= 0 or mass_per_shape <= 0:
        return np.zeros_like(grid)
    return number_shape * mass_flow / mass_per_shape


def load_csd(path) -> dict:
    """The stored inlet size distributions, ``{}`` if the file is missing."""
    try:
        with open(path) as handle:
            return json.load(handle)
    except FileNotFoundError:
        return {}


def shaped_number_flow(grid, mass_flow, density, kv, shape):
    """Crystal number flow [#/(um s)] carrying ``mass_flow`` [kg/s] with the
    mass distribution ``shape`` (``x_um``, ``mass_per_um``), interpolated
    onto the finite-volume cells of ``grid``. The last cell is kept empty:
    PharmaPy's top boundary copies it into a ghost cell, so in a dissolving
    vessel crystals there would flow in from beyond the grid."""
    grid = np.asarray(grid, dtype=float)
    dx = OneDFVMMechanism._cell_widths(grid)
    mass_density = np.interp(grid, np.asarray(shape["x_um"], dtype=float),
                             np.asarray(shape["mass_per_um"], dtype=float),
                             left=0.0, right=0.0)
    number_shape = np.maximum(mass_density, 0.0) / grid**3
    number_shape[-1] = 0.0
    mass_per_shape = density * kv * 1e-18 * np.sum(number_shape * grid**3 * dx)
    if mass_flow <= 0 or mass_per_shape <= 0:
        return np.zeros_like(grid)
    return number_shape * mass_flow / mass_per_shape


def crystal_number_flow(design, name, grid, density, kv):
    """The number flow of species ``name``'s crystals in ``design``: its
    stored shape if there is one, else the lognormal."""
    mass, mean, std = design.get("crystals", {}).get(name, (0.0, 1.0, 1.0))
    shape = design.get("csd", {}).get(name)
    if shape is not None:
        return shaped_number_flow(grid, mass, density, kv, shape)
    return lognormal_number_flow(grid, mass, density, kv, mean, std)


def liquid_mass_j(design, names, dissolve=()) -> np.ndarray:
    """The liquid mass flows [kg/s] in database order. The crystals of the
    species in ``dissolve`` are counted as dissolved."""
    liquid = np.array([design["liquid"].get(n, 0.0) for n in names],
                      dtype=float)
    for species in dissolve:
        mass = design.get("crystals", {}).get(species)
        if mass is not None:
            liquid[list(names).index(species)] += mass[0]
    return liquid


def slurry_flow(design, path_thermo, names, solvent, grid, kv=1.0,
                species=None) -> SlurryFlow:
    """``design`` as a ``SlurryFlow`` with one solid.

    ``species`` picks the crystals carried as solid (default: all of them);
    any other crystals in ``design`` are counted as dissolved. Several
    species make one mixed population: number flows add cell by cell, the
    composition is each species' share of the crystal mass, and the density
    is total mass / total crystal volume, so every species' mass is exact.
    """
    names = list(names)
    crystals = design.get("crystals", {})
    species = list(crystals) if species is None else list(species)
    grid = np.asarray(grid, dtype=float)
    densities = solid_densities(path_thermo, species)

    numbers = np.zeros_like(grid)
    masses = {}
    for name in species:
        masses[name] = crystals.get(name, (0.0,))[0]
        numbers += crystal_number_flow(design, name, grid, densities[name],
                                       kv)
    total = sum(masses.values())
    if total > 0:
        density = total / sum(m / densities[n] for n, m in masses.items())
    else:
        density = float(np.mean(list(densities.values())))
    solid_frac = np.zeros(len(names))
    for name, mass in masses.items():
        solid_frac[names.index(name)] = (mass / total if total > 0
                                         else 1.0 / len(masses))

    dissolve = [n for n in crystals if n not in species]
    return SlurryFlow(
        path_thermo=str(path_thermo), name_species=names,
        temp=float(design["temp"]),
        liquid_mass_j=liquid_mass_j(design, names, dissolve),
        name_solv=solvent, x_grid=grid, crystal_flow=numbers,
        solid_mass_frac=solid_frac, solid_density=density, kv=kv,
        target_components=species, solvent_name=solvent)


def slurry_stream(design, path_thermo, names, solvent, grids, kv=1.0,
                  species=None) -> MixedStream:
    """``design`` as a ``MixedStream``: the liquid, then one solid per
    species in ``species`` order (PharmaPy maps a feed's k-th solid onto the
    vessel's k-th solid).

    ``grids`` is one grid for every solid or a {species: grid} dict. Crystals
    of species not in ``species`` are counted as dissolved. As in
    ``continuous_filter.stream_from_flow``, each crystal density is per m**3
    of the whole stream, so a vessel multiplying it by the stream's flow
    reads back that solid's number flow.
    """
    names = list(names)
    crystals = design.get("crystals", {})
    species = list(crystals) if species is None else list(species)
    densities = solid_densities(path_thermo, species)
    dissolve = [n for n in crystals if n not in species]
    liquid_j = liquid_mass_j(design, names, dissolve)
    temp = float(design["temp"])
    liquid = LiquidStream(
        str(path_thermo), mass_flow=float(liquid_j.sum()),
        mass_frac=liquid_j / liquid_j.sum(), temp=temp, name_solv=solvent,
        verbose=False)

    solids = []
    for name in species:
        grid = np.asarray(grids[name] if isinstance(grids, dict) else grids,
                          dtype=float)
        solids.append((name, grid, crystal_number_flow(
            design, name, grid, densities[name], kv)))

    def crystal_volume(grid, numbers):
        dx = OneDFVMMechanism._cell_widths(grid)
        return kv * 1e-18 * float(np.sum(numbers * grid**3 * dx))

    slurry_vol_flow = float(liquid.vol_flow) + sum(
        crystal_volume(grid, numbers) for _, grid, numbers in solids)

    streams = [liquid]
    for name, grid, numbers in solids:
        mass_frac = np.zeros(len(names))
        mass_frac[names.index(name)] = 1.0
        solid = SolidPhase(str(path_thermo), mass=0, mass_frac=mass_frac,
                           temp=temp, verbose=False)
        mechanism = OneDFVMMechanism(
            solid, target_components=name, solvent_name=solvent,
            x_grid=grid, distrib_init=numbers / slurry_vol_flow,
            density=densities[name], kv=kv)
        mechanism.slurry_volume = slurry_vol_flow
        solid.mechanisms = mechanism
        streams.append(solid.to_stream())
    return MixedStream(streams)
