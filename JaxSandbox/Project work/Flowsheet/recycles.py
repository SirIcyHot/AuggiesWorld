"""Recycle streams shared by the ``Flowsheet_recycle*.py`` versions.

As specified for this project (FLOWSHEET_VERSIONS.md):

Filtrate 1 -> CR01H, whole and unaltered, refilled by "Feed A makeup"
    All of Filtrate 1 (A, B, a trace of C and F) goes back to CR01H through
    the Feed A inlet as it leaves F01H: same species, same composition,
    F01H's temperature. The fresh feed becomes "Feed A makeup" = Feed A -
    recycle, per species, never below zero, so only the A and B that the
    recycle does not bring are bought. CR01H then sees Feed A's A and B
    plus the filtrate's C and F, and nothing is purged. Only if the
    filtrate carries more A or B than Feed A feeds (start-up, while CR02H
    still holds its charge) is the whole filtrate scaled down by one factor,
    keeping its composition, until no species exceeds Feed A; the rest
    leaves as "Filtrate 1 purge" and ``buildup_warnings`` reports it.
    Without that cap the excess would circle the loop with a gain near 1
    (the tear did not converge at t = 0). ``RECYCLE_FRACTION`` below 1
    recycles only that share (0: a check of the machinery). The F fines in the filtrate (~0.4 % of it) enter CR01H
    counted as F in the liquid: the Feed A inlet is a liquid inlet. A
    ConcurrentVessel tear (``RecycleFeed``, ``RecycleVessel``).
    ``buildup_warnings`` reports any species the loop builds up.

W02H / W02R filtrates: split, one part washed back (``WASH_RECYCLE``)
    After F02H and F02R an ideal splitter makes "<block> filtrate A+B" (all
    the dissolved A and B) and "<block> filtrate H+rest" (H and every other
    dissolved species, plus the filtrate's fines). With ``WASH_RECYCLE``:
    - W02H: the H+rest part goes back to D02H's wash inlet and "W02H wash H
      makeup" tops up only the H it lacks; W02H filtrate A+B leaves.
    - W02R: the A+B part goes back to D02R's wash inlet and "W02R wash B
      makeup" tops up only the B it lacks; W02R filtrate H+rest leaves.
    Each is a RecycleFeed on the washer's own wash inlet (a self-link, so a
    tear): the recycle is capped only on the wash species (H, B) so it never
    brings more than the wash feeds; the rest of that part leaves as
    "<block> filtrate <part> purge". Every other species in it rides along
    whole and can only leave with the cake, which the report watches.
    ``WASH_RECYCLE = False`` restores the old layout: all four parts leave
    and both washes stay fresh.

Filtrate 2 -> TODO: not recycled yet.

The mixed feed temperature is the mass-weighted mean of makeup and recycle
temperatures, i.e. equal specific heats; both are mostly A and B.
"""

from __future__ import annotations

import copy
import types
from pathlib import Path
from types import SimpleNamespace

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

from stream_volume import holdup_text, volume_text
from PharmaPy.ConcurrentVessel import ConcurrentVessel, CoupledInlet, StreamLink

# Share of Filtrate 1 recycled. 1 is the design (all of it); 0 keeps the
# recycle wired (tear and all) but carrying nothing, which must reproduce
# the no-recycle flowsheet: a check of the machinery.
RECYCLE_FRACTION = 1.0

# The wash filtrate split: these go to the "A+B" stream, the rest to "H+rest".
SPLIT_AB = ("A", "B")

# Build-up check: a species whose Filtrate 1 flow exceeds its no-recycle
# flow by more than this share is reported as building up.
BUILDUP_TOL = 0.2

# Wash filtrate recycles (module docstring). block: (washer vessel, wash
# label, part sent back, part that leaves).
WASH_RECYCLE = True
WASH_LOOPS = {"W02H": ("D02H", "W02H wash H", "H+rest", "A+B"),
              "W02R": ("D02R", "W02R wash B", "A+B", "H+rest")}
WASH_INLET = 1  # D02H / D02R: inlet 0 the cake, 1 the wash

RECYCLE_NAMES = {"Feed A": "Feed A makeup"}


# ------------------------------------------------------------ species logic
def recycle_share(filtrate_j, target_j, fraction=None):
    """The share of the whole filtrate recycled: ``fraction``, lowered if
    needed so that no species the target carries exceeds the target."""
    fraction = RECYCLE_FRACTION if fraction is None else fraction
    filtrate_j = np.maximum(np.asarray(filtrate_j, dtype=float), 0.0)
    target_j = np.asarray(target_j, dtype=float)
    over = (target_j > 0.0) & (fraction * filtrate_j > target_j)
    # JAX sandbox: where() over the whole array, not a boolean-mask index on
    # the over-set, whose length a trace cannot know. `over` implies
    # target_j / filtrate_j < fraction, so the minimum picks the same value
    # the masked version did, and falls back to fraction when none is over.
    safe = np.where(filtrate_j > 0.0, filtrate_j, 1.0)
    return np.as_float(np.min(np.where(over, target_j / safe, fraction)))


def whole_recycle(filtrate_j, target_j, fraction=None):
    """The filtrate recycled: one share of every species, so its
    composition is unaltered (``recycle_share``)."""
    filtrate_j = np.maximum(np.asarray(filtrate_j, dtype=float), 0.0)
    return recycle_share(filtrate_j, target_j, fraction) * filtrate_j


def makeup(target_j, recycled_j):
    """Fresh feed that tops ``recycled_j`` up to ``target_j``."""
    return np.maximum(np.asarray(target_j, dtype=float)
                      - np.asarray(recycled_j, dtype=float), 0.0)


def split_ab(liquid_j, names):
    """(A+B part, rest) of a liquid mass_j, by ``SPLIT_AB``."""
    liquid_j = np.asarray(liquid_j, dtype=float)
    mask = np.array([n in SPLIT_AB for n in names])
    return np.where(mask, liquid_j, 0.0), np.where(mask, 0.0, liquid_j)


def mixed_temp(parts):
    """Mass-weighted temperature of (temp, mass_j) parts."""
    masses = [np.sum(m) for _, m in parts]
    total = sum(masses)
    # JAX sandbox: where(), not a branch on the total.
    safe = np.where(total > 0.0, total, 1.0)
    weighted = sum(t * m for (t, _), m in zip(parts, masses)) / safe
    return np.where(total > 0.0, weighted, parts[0][0])


# ------------------------------------------------------------ the CR01H feed

def _rebound(value, memo):
    """``value`` with every vessel inside it remapped to ``memo``'s copy.

    A filtrate callable is a closure that captured a ``LiveOutlet`` on the
    source vessel. ``copy.deepcopy`` treats a function as atomic, so a deep
    copy of the flowsheet -- which a JAX/CasADi trace makes, and so does the
    results replay -- used to leave that closure pointing at the ORIGINAL
    vessel while ``RecycleFeed.source`` was remapped to the copy. The tear
    then read the original's last evaluation: plain numbers from outside the
    trace, carrying no dependence on the states being traced, so the traced
    d(alg)/dx came out exactly zero and the recycle was decoupled from the
    flowsheet feeding it. Rebuilding the function over remapped cells keeps
    the closure on the same vessel as ``source``; ``wash_part`` wraps a
    filtrate closure in another closure, hence the recursion.
    """
    if isinstance(value, types.FunctionType):
        cells = value.__closure__

        if not cells:
            return value

        return types.FunctionType(
            value.__code__, value.__globals__, value.__name__,
            value.__defaults__,
            tuple(types.CellType(_rebound(cell.cell_contents, memo))
                  for cell in cells))

    if isinstance(value, types.ModuleType):
        # The full tier's closures capture their base flowsheet module, which
        # deepcopy refuses to pickle and which holds no per-solve state worth
        # copying. Shared, as before.
        return value

    return copy.deepcopy(value, memo)


class RecycleFeed(CoupledInlet):
    """A fresh liquid feed turned into makeup + recycle.

    ``filtrate`` () -> (temp, mass_j [kg/s]) is the source's whole filtrate
    (its fines counted with their species) at the point the source was last
    evaluated. The tear this coupling
    closes carries the recycle itself, {"temp", "recycle"}, so ConcurrentVessel
    can iterate it (or carry it as algebraic states); the vessel is served
    the mixed feed, {"temp", "mass_flow", "mass_frac"}.
    """

    def __init__(self, source, filtrate, feed_stream):
        super().__init__(source)
        self.filtrate = filtrate
        self.target = (float(feed_stream.mass_flow)
                       * np.asarray(feed_stream.mass_frac, dtype=float))
        self.feed_temp = float(feed_stream.temp)
        self.served = None
        # The Filtrate 1 split as the solve saw it: (time [s], share
        # recycled, whole filtrate [kg/s]) per evaluation. ``split_history``
        # tidies it, ``split_summary`` reports it.
        self.share_log = []
        self._last_split = None

    # --- the tear
    def tear_layout(self):
        return [("temp", 1), ("recycle", self.target.size)]

    def tear_scales(self):
        return {"temp": 300.0,
                "recycle": np.where(self.target > 0, self.target,
                                    float(self.target.max()))}

    def priming(self):
        return {"temp": self.feed_temp,
                "recycle": np.zeros_like(self.target)}

    def live_values(self):
        if self.source is None:
            raise RuntimeError("This recycle was copied without its source; "
                               "solve through the ConcurrentVessel.")
        if getattr(self.source, "_last_evaluation", None) is None:
            raise RuntimeError("Recycle source not evaluated yet.")
        temp, liquid = self.filtrate()
        liquid = np.maximum(np.asarray(liquid, dtype=float), 0.0)
        share = recycle_share(liquid, self.target)
        self._last_split = (share, np.as_float(liquid.sum()))
        return {"temp": np.as_float(temp), "recycle": share * liquid}

    @staticmethod
    def physical(values):
        return {"temp": np.as_float(values["temp"]),
                "recycle": np.maximum(np.asarray(values["recycle"],
                                                 dtype=float), 0.0)}

    # --- what the vessel receives
    def evaluate_inputs(self, time):
        values = super().evaluate_inputs(time)  # the recycle, as served
        recycled = np.maximum(values["recycle"], 0.0)
        fresh = makeup(self.target, recycled)
        mixed = fresh + recycled
        total = np.as_float(mixed.sum())
        self.served = SimpleNamespace(temp=values["temp"], recycled=recycled,
                                      fresh=fresh)
        if self._last_split is not None and not np.is_traced(mixed):
            self.share_log.append((float(time), *self._last_split))
        return {
            "temp": mixed_temp([(self.feed_temp, fresh),
                                (values["temp"], recycled)]),
            "mass_flow": total,
            "mass_frac": np.where(total > 0, mixed / np.where(total > 0,
                                                              total, 1.0),
                                  self.target / self.target.sum()),
        }

    def __deepcopy__(self, memo):
        copied = type(self).__new__(type(self))
        memo[id(self)] = copied
        for name, value in self.__dict__.items():
            if name == "source":
                copied.source = memo.get(id(value))
            elif name == "filtrate":
                # Rebound onto the copied vessel, not left on the original:
                # see _rebound.
                copied.filtrate = _rebound(value, memo)
            else:
                copied.__dict__[name] = copy.deepcopy(value, memo)
        return copied


class RecycleVessel(ConcurrentVessel):
    """ConcurrentVessel whose tears may be ``RecycleFeed`` couplings, which
    describe their own tear fields, scales and first guess."""

    def product_fraction_of(self, member_name):
        # A RecycleFeed takes part of a filter's filtrate, not of the
        # source's outlet, which the cake link already takes whole.
        return 1.0 - sum(link.fraction for link in self.links
                         if link.source == member_name
                         and not isinstance(getattr(link, "coupling", None),
                                            RecycleFeed))

    def _tear_layout(self, link):
        coupling = getattr(link, "coupling", None)
        if hasattr(coupling, "tear_layout"):
            return coupling.tear_layout()
        return super()._tear_layout(link)

    def _priming_values(self, link):
        if hasattr(link.coupling, "priming"):
            try:
                return link.coupling.live_values()
            except RuntimeError:
                return link.coupling.priming()
        return super()._priming_values(link)

    def _choose_tear_scales(self, values):
        scales = super()._choose_tear_scales(values)
        for link in self.tears:
            if hasattr(link.coupling, "tear_scales"):
                scales[link.label] = link.coupling.tear_scales()
        return scales


def make_recycle_vessel(cv):
    """Give an existing ConcurrentVessel the RecycleVessel behaviour."""
    if not isinstance(cv, RecycleVessel):
        cv.__class__ = type(f"Recycle{type(cv).__name__}",
                            (RecycleVessel, type(cv)), {})
    return cv


def attach_feed_recycle(cv, source, sink, inlet, filtrate,
                        name="Filtrate 1 recycle"):
    """Turn ``sink``'s fresh liquid inlet ``inlet`` into makeup + a recycle
    of ``source``'s filtrate (``filtrate`` () -> (temp, mass_j))."""
    import copy
    make_recycle_vessel(cv)
    member = cv.members[sink]
    feed = copy.deepcopy(member.inlet_connections[inlet].stream)
    link = StreamLink(source, sink, inlet=inlet, name=name)
    if source == sink:
        # A washer's filtrate back to its own wash inlet: ConcurrentVessel
        # refuses a self-link (a well-mixed outlet returned whole changes
        # nothing), but a filtrate part is not the outlet. Registered by
        # hand; the evaluation order makes it a tear.
        link.inlet_index = inlet
        cv.links.append(link)
        cv.solver_state_collection = None
        cv._eval_key = None
    else:
        cv.add_link(link)
    connection = member.make_stream_connection(feed)
    coupling = RecycleFeed(cv.members[source], filtrate, feed)
    for phase in connection.stream:
        phase.DynamicInlet = coupling
    connections = list(member.inlet_connections)
    connections[link.inlet_index] = connection
    member.inlet_connections = connections
    link.coupling = coupling
    return coupling


def wash_part(filtrate, part, names):
    """() -> (temp, mass_j) of one part of a washer's filtrate.
    ``filtrate`` () -> (temp, liquid mass_j, fines mass_j); the fines go
    with H+rest."""
    def live():
        temp, liquid, fines = filtrate()
        ab, rest = split_ab(liquid, names)
        if part == "A+B":
            return temp, ab
        return temp, rest + np.maximum(np.asarray(fines, dtype=float), 0.0)
    return live


def attach_wash_recycles(cv, filtrate_of, names):
    """Wire both wash loops (``WASH_LOOPS``) when ``WASH_RECYCLE``.
    ``filtrate_of(vessel name)`` -> () -> (temp, liquid mass_j, fines
    mass_j) of that washer's filtrate. Returns {block: RecycleFeed}."""
    couplings = {}
    if not WASH_RECYCLE:
        return couplings
    for block, (vessel, _, back, _) in WASH_LOOPS.items():
        couplings[block] = attach_feed_recycle(
            cv, vessel, vessel, WASH_INLET,
            wash_part(filtrate_of(vessel), back, names),
            name=f"{block} filtrate {back} recycle")
    return couplings


def feed_coupling(cv, name="Filtrate 1 recycle"):
    """The RecycleFeed of the link labelled ``name``."""
    for link in cv.links:
        if link.label == name:
            return link.coupling
    raise KeyError(name)


# ------------------------------------------------------------ the split
_trapz = getattr(np, "trapezoid", None) or np.trapz


# The log holds every evaluation, the solver's trial steps and Krylov
# probes included, so a few isolated points stray from the solution. A
# rolling median over SPLIT_SMOOTH evaluations drops them; the purge counts
# as running while under 1 - PURGE_TOL of the filtrate is recycled.
SPLIT_SMOOTH = 9
PURGE_TOL = 1e-3


def _rolling_median(values, window):
    if window < 2 or values.size < window:
        return values
    half = window // 2
    padded = np.pad(values, half, mode="edge")
    view = np.lib.stride_tricks.sliding_window_view(padded, window)
    return np.median(view, axis=1)


def split_history(log, smooth=True):
    """(time [s], share recycled, whole filtrate [kg/s]) arrays from a
    ``RecycleFeed.share_log``: in time order, the last evaluation kept at
    each time, then (``smooth``) a rolling median that drops stray trial
    evaluations."""
    if not log:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    by_time = {}
    for time, share, flow in log:
        by_time[time] = (share, flow)
    times = np.array(sorted(by_time))
    share = np.array([by_time[t][0] for t in times])
    flow = np.array([by_time[t][1] for t in times])
    if smooth:
        share = _rolling_median(share, SPLIT_SMOOTH)
        flow = _rolling_median(flow, SPLIT_SMOOTH)
    return times, share, flow


def split_summary(log):
    """How Filtrate 1 was split between recycle and purge over the run."""
    times, share, flow = split_history(log)
    if times.size == 0:
        return None
    purging = share < 1.0 - PURGE_TOL
    k = int(np.argmin(share))
    purged = (1.0 - share) * flow
    return {
        "share_end": float(share[-1]),
        "share_min": float(share[k]),
        "time_min_h": float(times[k] / 3600.0),
        "purge_until_h": (float(times[purging][-1] / 3600.0)
                          if purging.any() else 0.0),
        "purged_kg": float(_trapz(purged, times)),
        "filtrate_kg": float(_trapz(flow, times)),
    }


def print_split(summary):
    if summary is None:
        return
    s = summary
    print("\nFiltrate 1 split (recycled / purged), the purge leaving the "
          "plant:")
    print(f"  at the end      {s['share_end']:>7.2%} / "
          f"{1 - s['share_end']:.2%}")
    print(f"  lowest          {s['share_min']:>7.2%} / "
          f"{1 - s['share_min']:.2%}  at {s['time_min_h']:.2f} h")
    if s["purge_until_h"] > 0:
        print(f"  purging until   {s['purge_until_h']:.2f} h; "
              f"{s['purged_kg']:.3g} kg purged of {s['filtrate_kg']:.3g} kg "
              f"filtrate ({s['purged_kg'] / s['filtrate_kg']:.2%})")
    else:
        print("  nothing purged during the run")


def plot_split(log, path):
    """Share of Filtrate 1 recycled and purged against time."""
    import matplotlib.pyplot as plt
    raw = split_history(log, smooth=False)
    times, share, flow = split_history(log)
    if times.size == 0:
        return None
    hours = times / 3600.0
    np.savetxt(Path(path).with_suffix(".csv"),  # raw: re-plot with log_from_csv
               np.column_stack([raw[0] / 3600.0, raw[1], raw[2] * 1e3]), delimiter=",",
               header="time_h,share_recycled,filtrate_g_s", comments="",
               fmt="%.6g")
    fig, (ax_s, ax_f) = plt.subplots(2, 1, figsize=(8.5, 6.5))
    ax_s.plot(hours, 100 * share, color="#2a78d6", lw=2, label="recycled")
    ax_s.plot(hours, 100 * (1 - share), color="#eb6834", lw=2,
              label="purged (leaves the plant)")
    ax_s.set_ylabel("Share of Filtrate 1 [%]")
    ax_s.set_xlabel("Time [h]  (linear to 0.1 h, log after)")
    ax_s.set_ylim(-3, 103)
    ax_s.legend(frameon=False, loc="center right", fontsize=9)
    ax_s.set_title("Filtrate 1 split between recycle to CR01H and purge",
                   loc="left", fontsize=11)
    ax_f.plot(hours, 1e3 * share * flow, color="#2a78d6", lw=2,
              label="recycled")
    ax_f.plot(hours, 1e3 * (1 - share) * flow, color="#eb6834", lw=2,
              label="purged")
    ax_f.set_ylabel("Mass flow [g/s]")
    ax_f.set_xlabel("Time [h]  (linear to 0.1 h, log after)")
    ax_f.set_title("Filtrate 1 recycle and purge flows", loc="left",
                   fontsize=11)
    ax_f.legend(frameon=False, loc="center right", fontsize=9)
    from matplotlib.ticker import FuncFormatter
    for ax in (ax_s, ax_f):
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xlim(0.0, hours[-1] * 1.05)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.grid(True, color="#e5e4e0", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def log_from_csv(path):
    """A ``share_log`` back from the CSV ``plot_split`` writes, so the split
    can be re-summarised and re-plotted without a solve."""
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return [(h * 3600.0, s, f / 1e3) for h, s, f in data]


# ------------------------------------------------------------ the report
def recycle_table(table, names, stream, feed_temp_a):
    """The no-recycle stream table (``stream`` entries: temp, liquid,
    solids) turned into the recycle flowsheet's, at the final time.

    Feed A becomes its makeup and Filtrate 1 splits into what goes back and
    what is purged (nothing, at ``RECYCLE_FRACTION`` 1); each wash filtrate
    splits into its A+B and H+rest streams. The recycle is shown with its
    fines as solids, as it leaves F01H.
    """
    out = {}
    feed_a = table["Feed A"]
    filt_1 = table["Filtrate 1"]
    filt_j = np.asarray(filt_1.liquid, dtype=float).copy()
    for n, m in filt_1.solids.items():
        filt_j[names.index(n)] += m
    frac = recycle_share(filt_j, feed_a.liquid)
    rec_liquid = frac * np.maximum(np.asarray(filt_1.liquid, dtype=float), 0.0)
    rec_solids = {n: frac * m for n, m in filt_1.solids.items()}
    # What CR01H receives: the fines are counted with their species.
    rec_j = rec_liquid.copy()
    for n, m in rec_solids.items():
        rec_j[names.index(n)] += m

    # Wash loops: the share of the returned part that the wash takes (capped
    # on the wash species) and the makeup that tops it up.
    wash = {}
    for block, (_, wash_label, back, _) in WASH_LOOPS.items():
        filt = table.get(f"{block} filtrate")
        if not WASH_RECYCLE or filt is None:
            continue
        ab, rest = split_ab(filt.liquid, names)
        part_j = ab.copy() if back == "A+B" else rest.copy()
        if back == "H+rest":
            for n, m in filt.solids.items():
                part_j[names.index(n)] += m
        target = np.asarray(table[wash_label].liquid, dtype=float)
        share = recycle_share(part_j, target, 1.0)
        wash[block] = (share, makeup(target, share * part_j))

    for label, entry in table.items():
        if label == "Feed A":
            out["Feed A makeup"] = stream(feed_a.temp,
                                          makeup(feed_a.liquid, rec_j))
            out["Filtrate 1 recycle"] = stream(filt_1.temp, rec_liquid,
                                               rec_solids)
        elif label == "Filtrate 1":
            out[label] = entry
            out["Filtrate 1 purge"] = stream(
                filt_1.temp, filt_1.liquid - rec_liquid,
                {n: m - rec_solids[n] for n, m in filt_1.solids.items()})
        elif label in ("W02H filtrate", "W02R filtrate"):
            block = label[:4]
            ab, rest = split_ab(entry.liquid, names)
            parts = {"A+B": (ab, {}), "H+rest": (rest, dict(entry.solids))}
            out[label] = entry
            for part, (liquid, solids) in parts.items():
                if WASH_RECYCLE and part == WASH_LOOPS[block][2]:
                    share = wash[block][0]
                    out[f"{block} filtrate {part} recycle"] = stream(
                        entry.temp, share * liquid,
                        {n: share * m for n, m in solids.items()})
                    out[f"{block} filtrate {part} purge"] = stream(
                        entry.temp, (1.0 - share) * liquid,
                        {n: (1.0 - share) * m for n, m in solids.items()})
                else:
                    out[f"{block} filtrate {part}"] = stream(entry.temp,
                                                             liquid, solids)
        elif WASH_RECYCLE and label in WASH_MAKEUP:
            block = label[:4]
            out[WASH_MAKEUP[label]] = stream(entry.temp, wash[block][1])
        else:
            out[label] = entry
    return out


WASH_MAKEUP = {"W02H wash H": "W02H wash H makeup",
               "W02R wash B": "W02R wash B makeup"}

PLANT_IN_BASE = ("Feed A makeup", "Feed C", "A push", "W02H wash H",
                 "Feed H", "CR02R makeup", "Feed B", "W02R wash B", "Feed L")
PLANT_OUT_BASE = ("Filtrate 1 purge", "W02H filtrate A+B",
                  "W02H filtrate H+rest", "Filtrate 2", "W02R filtrate A+B",
                  "W02R filtrate H+rest", "D03R product")
UNIT_BALANCES_BASE = {
    "CR01H": (("Feed A makeup", "Filtrate 1 recycle", "Feed C"),
              ("CR01H out",)),
    "CR02H": (("CR01H out", "A push"), ("CR02H out",)),
    "F01H": (("CR02H out",), ("F01H cake", "Filtrate 1")),
    "Split 1": (("Filtrate 1",), ("Filtrate 1 recycle", "Filtrate 1 purge")),
    "W02H": (("F01H cake", "W02H wash H"), ("W02H cake", "W02H filtrate")),
    "Split H": (("W02H filtrate",),
                ("W02H filtrate A+B", "W02H filtrate H+rest")),
    "D01H": (("W02H cake", "Feed H"), ("D01H out",)),
    "CR02R": (("D01H out", "CR02R makeup"), ("CR02R out",)),
    "D01R": (("CR02R out", "Feed B"), ("D01R out",)),
    "F01R": (("D01R out",), ("F01R cake", "Filtrate 2")),
    "W02R": (("F01R cake", "W02R wash B"), ("W02R cake", "W02R filtrate")),
    "Split R": (("W02R filtrate",),
                ("W02R filtrate A+B", "W02R filtrate H+rest")),
    "D03R": (("W02R cake", "Feed L"), ("D03R product",)),
}


def _wash_label(label):
    """A base-layout label as the wash-recycle layout names it."""
    if label in WASH_MAKEUP:
        return [WASH_MAKEUP[label]]
    for block, (_, _, back, _) in WASH_LOOPS.items():
        if label == f"{block} filtrate {back}":
            return [f"{label} recycle", f"{label} purge"]
    return [label]


def plant_in():
    if not WASH_RECYCLE:
        return PLANT_IN_BASE
    return tuple(n for s in PLANT_IN_BASE for n in _wash_label(s))


def plant_out():
    if not WASH_RECYCLE:
        return PLANT_OUT_BASE
    recycled = {f"{b} filtrate {back} recycle"
                for b, (_, _, back, _) in WASH_LOOPS.items()}
    return tuple(n for s in PLANT_OUT_BASE for n in _wash_label(s)
                 if n not in recycled)


def unit_balances():
    if not WASH_RECYCLE:
        return UNIT_BALANCES_BASE
    out = {}
    for unit, (ins, outs) in UNIT_BALANCES_BASE.items():
        ins = [n for s in ins for n in _wash_label(s)]
        outs = [n for s in outs for n in _wash_label(s)]
        if unit in ("W02H", "W02R"):
            back = WASH_LOOPS[unit][2]
            ins.append(f"{unit} filtrate {back} recycle")
        out[unit] = (tuple(ins), tuple(outs))
    return out


def recycle_names():
    names = dict(RECYCLE_NAMES)
    if WASH_RECYCLE:
        names.update(WASH_MAKEUP)
    return names


# Old names, kept for importers: the layout as configured at import.
PLANT_IN, PLANT_OUT, UNIT_BALANCES = plant_in(), plant_out(), unit_balances()


def total(entry) -> float:
    return float(np.sum(entry.liquid)) + sum(entry.solids.values())


def species_flows(entry, names) -> np.ndarray:
    """mass_j of a stream entry, solids counted with their species."""
    flows = np.asarray(entry.liquid, dtype=float).copy()
    for n, m in entry.solids.items():
        flows[names.index(n)] += m
    return flows


def buildup_warnings(table, names, reference=None, settling=None,
                     tol=BUILDUP_TOL):
    """Signs that the Filtrate 1 loop builds something up, as text lines.

    - Filtrate 1 purged at the design ``RECYCLE_FRACTION`` 1: the filtrate
      carried more A or B than Feed A feeds, so part of it had to leave;
    - a species whose Filtrate 1 flow exceeds the no-recycle run's
      (``reference``: {stream label: entry}) by more than ``tol``;
    - CR01H or CR02H still changing by over 1 % at the end (``settling``:
      {unit: relative change over the last 10 % of the run}).
    """
    lines = []
    feed = table["Feed A makeup"]
    recycled = species_flows(table["Filtrate 1 recycle"], names)
    fresh = np.asarray(feed.liquid, dtype=float)
    target = fresh + recycled
    if reference is not None and "Feed A" in reference:
        target = np.asarray(reference["Feed A"].liquid, dtype=float)
    purge = total(table["Filtrate 1 purge"])
    if RECYCLE_FRACTION == 1.0 and purge > 1e-6 * total(table["Filtrate 1"]):
        filt = species_flows(table["Filtrate 1"], names)
        over = [f"{n} {filt[j] * 1e3:.4g} > {target[j] * 1e3:.4g}"
                for j, n in enumerate(names)
                if target[j] > 0 and filt[j] > target[j] * (1 + 1e-9)]
        lines.append(f"Filtrate 1 purged {purge * 1e3:.4g} g/s: it carries "
                     "more than Feed A feeds (" + ", ".join(over)
                     + " g/s), so only part of it can return")
    if reference is not None and "Filtrate 1" in reference:
        now = species_flows(table["Filtrate 1"], names)
        before = species_flows(reference["Filtrate 1"], names)
        for j, n in enumerate(names):
            if now[j] > 1e-9 and now[j] > (1 + tol) * before[j]:
                lines.append(f"{n}: Filtrate 1 carries {now[j] * 1e3:.4g} "
                             f"g/s, {now[j] / max(before[j], 1e-30):.2f}x the "
                             "no-recycle run")
    if WASH_RECYCLE and reference is not None:
        for block, (vessel, _, back, _) in WASH_LOOPS.items():
            label = f"{block} filtrate"
            if label not in reference or label not in table:
                continue
            now = species_flows(table[label], names)
            before = species_flows(reference[label], names)
            for j, n in enumerate(names):
                if now[j] > 1e-9 and now[j] > (1 + tol) * before[j]:
                    lines.append(f"{n}: {label} carries {now[j] * 1e3:.4g} g/s, "
                                 f"{now[j] / max(before[j], 1e-30):.2f}x the "
                                 f"no-recycle run (the {back} loop)")
            purge = table.get(f"{label} {back} purge")
            if purge is not None and total(purge) > 1e-6 * total(table[label]):
                lines.append(f"{label} {back} purged {total(purge) * 1e3:.4g} "
                             "g/s: it brings back more than the wash feeds")
    watched = ("CR01H", "CR02H") + (("D02H", "D02R") if WASH_RECYCLE else ())
    for unit in watched:
        if settling and settling.get(unit, 0.0) > 0.01:
            lines.append(f"{unit} still changing {settling[unit]:.1%} over "
                         "the last 10 % of the run: the loop may not have "
                         "settled")
    return lines


def print_buildup(lines):
    if not lines:
        print("\nBuild-up check: nothing builds up in the recycle loops.")
        return
    print("\nBUILD-UP WARNING (recycle loops):")
    for line in lines:
        print(f"  ! {line}")


def print_recycle_report(table, names, fresh_reference, holdup=None):
    """Streams, mass closures and fresh-feed savings at the final time.
    ``fresh_reference``: the no-recycle fresh feeds {label: stream};
    ``holdup``: {row: vessel holdup [L]} (stream_volume.HOLDUP_ROWS)."""
    print("\nStreams at the final time [g/s; L/s at the steady-state "
          "density]:")
    print(f"  {'stream':<22}{'T [K]':>8}{'total':>10}{'solids':>10}{'L/s':>11}{'holdup L':>10}  "
          "main components")
    for label, item in table.items():
        main = sorted(zip(item.liquid, names), reverse=True)[:4]
        text = ", ".join(f"{n} {m * 1e3:.4g}" for m, n in main if m > 1e-9)
        solid = ", ".join(f"{n} {m * 1e3:.4g}" for n, m in item.solids.items()
                          if m > 1e-9)
        print(f"  {label:<22}{item.temp:>8.2f}{total(item) * 1e3:>10.4f}"
              f"{sum(item.solids.values()) * 1e3:>10.4f}"
              f"{volume_text(label, item, names):>11}"
              f"{holdup_text(label, holdup):>10}  {text}"
              + (f" | solid {solid}" if solid else ""))

    print("\nMass closure [g/s], (in - out) at the final time:")
    for unit, (ins, outs) in unit_balances().items():
        mass_in = sum(total(table[s]) for s in ins)
        mass_out = sum(total(table[s]) for s in outs)
        rel = (mass_in - mass_out) / mass_in if mass_in else 0.0
        print(f"  {unit:<8}in {mass_in * 1e3:>9.4f}  out {mass_out * 1e3:>9.4f}"
              f"  gap {(mass_in - mass_out) * 1e3:>9.5f} ({rel:>7.2%})")
    plant_in_ = sum(total(table[s]) for s in plant_in())
    plant_out_ = sum(total(table[s]) for s in plant_out())
    print(f"  {'Plant':<8}in {plant_in_ * 1e3:>9.4f}  out {plant_out_ * 1e3:>9.4f}"
          f"  gap {(plant_in_ - plant_out_) * 1e3:>9.5f} "
          f"({(plant_in_ - plant_out_) / plant_in_:>7.2%})")

    print("\nFresh feed saved by the recycle [g/s]:")
    for old, new in recycle_names().items():
        before = fresh_reference[old]
        after = table[new]
        parts = ", ".join(
            f"{n} {b * 1e3:.4g} -> {a * 1e3:.4g}"
            for n, b, a in zip(names, before.liquid, after.liquid)
            if b > 1e-12 or a > 1e-12)
        saved = 1.0 - total(after) / total(before)
        print(f"  {new:<20} {parts}  ({saved:.1%} less fresh feed)")


def load_reference(path, names, stream):
    """{label: entry} from a saved streams JSON, ``{}`` if it is missing."""
    import json
    from pathlib import Path
    path = Path(path)
    if not path.exists():
        print(f"\n(no no-recycle reference at {path}; build-up check runs "
              "without it)")
        return {}
    saved = json.loads(path.read_text())["streams"]
    return {label: stream(s["temp"],
                          np.array([s["liquid"].get(n, 0.0) for n in names]),
                          s.get("solid", s.get("solids", {})))
            for label, s in saved.items()}
