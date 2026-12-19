"""Volume flow of a flowsheet stream [L/s] from its mass flows.

The stream tables report each liquid or slurry stream's volume flow next to
its mass flow. The density is the steady-state one: the stream as it is at
the final time. PharmaPy's own mixing rule is used (``getDensityMix``):
ideal mixing of constant pure-component densities from the compound
database, liquid and solid each with their own. So

    V = sum_j m_liquid_j / rho_liq_j + sum_k m_solid_k / rho_solid_k

which is the liquid volume plus the crystal volume of a slurry. PharmaPy's
densities do not depend on temperature, so neither does V.

Each vessel's holdup [L] goes on the row of the stream it discharges
(``HOLDUP_ROWS``): its residence time at the final time (vessel volume /
outlet volume flow) times that discharge's L/s. Every phase drains at the
same Q / V in a well-mixed vessel, so this is the liquid plus crystal
volume of the vessel's contents, at the same densities as the L/s column.
The wash vessels D02H and D02R discharge straight into their filters
inside the W02H and W02R blocks, so their holdup shows on the block's
filtrate row.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

DB_PATH = (Path(__file__).resolve().parents[2] / "compounddatabase"
           / "compound_databaseActual.json")


@lru_cache(maxsize=None)
def densities(db_path: str = str(DB_PATH)) -> dict:
    """{species: (rho_liq, rho_solid)} [kg/m3] from the compound database."""
    data = json.loads(Path(db_path).read_text())
    return {name: (float(entry["rho_liq"]), float(entry["rho_solid"]))
            for name, entry in data.items()
            if "rho_liq" in entry and "rho_solid" in entry}


def volume_flow(liquid, solids=None, names=None) -> float:
    """Volume flow [L/s] of a stream.

    ``liquid``: dissolved mass flows [kg/s], an array in ``names`` order or a
    {species: kg/s} dict. ``solids``: {species: kg/s} of crystals.
    """
    rho = densities()
    if isinstance(liquid, dict):
        items = liquid.items()
    else:
        items = zip(names, np.ravel(np.asarray(liquid, dtype=float)))
    volume = sum(max(float(m), 0.0) / rho[n][0] for n, m in items)
    volume += sum(max(float(m), 0.0) / rho[n][1]
                  for n, m in (solids or {}).items())
    return volume * 1e3  # m3/s -> L/s


def entry_volume(entry, names) -> float:
    """``volume_flow`` of a stream-table entry (``.liquid``, ``.solids``)."""
    return volume_flow(entry.liquid, getattr(entry, "solids", None), names)


def record_volume(record) -> float:
    """``volume_flow`` of a saved streams-JSON record ({"liquid", "solid"})."""
    return volume_flow(record["liquid"], record.get("solid", {}))


def is_cake(label: str) -> bool:
    """Wet cakes are not pumped as liquid or slurry: no volume flow shown."""
    return "cake" in label.lower()


def volume_text(label, entry, names, fmt=".4g") -> str:
    """The L/s cell of a stream table: blank for a wet cake."""
    return "" if is_cake(label) else format(entry_volume(entry, names), fmt)


# Vessel -> the stream-table row its holdup is shown on.
HOLDUP_ROWS = {"CR01H": "CR01H out", "CR02H": "CR02H out",
               "D02H": "W02H filtrate", "D01H": "D01H out",
               "CR02R": "CR02R out", "D01R": "D01R out",
               "D02R": "W02R filtrate", "D03R": "D03R product"}


def holdup_litres(vessel_vol, outlet_vol_flow, outlet_entry, names) -> float:
    """A vessel's holdup [L]: residence time (``vessel_vol`` [m3] /
    ``outlet_vol_flow`` [m3/s]) times its discharge's volume flow [L/s]."""
    if outlet_vol_flow <= 0:
        return float("nan")
    return (float(vessel_vol) / float(outlet_vol_flow)
            * entry_volume(outlet_entry, names))


def holdup_text(label, holdups, fmt=".4g") -> str:
    """The holdup cell of a stream table: blank unless a vessel discharges
    into this row."""
    value = (holdups or {}).get(label)
    return "" if value is None else format(value, fmt)
