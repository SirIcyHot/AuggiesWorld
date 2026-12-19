"""Flowsheet maps: one per model, plus an overview of how the models differ.

Each map draws the same plant layout::

    CR01H -> CR02H -> F01H -> W02H -> D01H -> CR02R -> D01R -> F01R -> W02R
          -> D03R

with every stream's phases and contents at the final time, a badge on each
vessel naming its solids model, the model's assumptions, and the scripts
that solve it (solver, coupling, run time). Models with the recycle streams
add the recycle layer: all of Filtrate 1 back to CR01H (wired) and each
wash filtrate split into A+B and H+rest, W02H's H+rest and W02R's A+B
back to their own wash inlet (recycles.WASH_RECYCLE).

What each model assumes is in ``flowsheet_profiles.py``; the flows come from
each model's saved streams JSON, so drawing needs no solve. The ``full``
model's map also shows each unit op's PharmaPy class, read from a solve of
``full/Coupled/Flowsheet.py`` (cached in ``full/Coupled/results/
flowsheet_map_cache.json``; ``--solve`` refreshes it, ~60 min).

Each wash block is two unit ops, drawn as one block: W02H is the D02H
dissolver (H) and the F02H filter; W02R is the D02R dissolver (B) and the
F02R filter.

Run it from the activated environment::

    conda activate PharmaPy
    python flowsheet_visual.py --no-show             # every model + overview
    python flowsheet_visual.py --model lite_recycle  # one model (repeatable)
    python flowsheet_visual.py --solve --model full  # re-solve the full model

Files: ``flowsheet_map.{png,svg,pdf}`` and ``flowsheet_stream_table.{png,
svg,pdf}`` in each model's results folder (``out`` in its profile), and
``flowsheet_versions_overview.{png,svg,pdf}`` next to this script. The SVG
and PDF keep live, editable text (Inkscape, Illustrator, PowerPoint, Word:
insert the SVG, then Convert to Shape).
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

HERE = Path(__file__).resolve().parent          # Project work/Flowsheet
sys.path.insert(0, str(HERE))
from stream_volume import is_cake, record_volume  # noqa: E402
from flowsheet_profiles import (  # noqa: E402
    MODELS, SHARED_ASSUMPTIONS, SOLIDS_KINDS, VESSELS)

CACHE_PATH = HERE / "full/Coupled/results/flowsheet_map_cache.json"
OVERVIEW_PATH = HERE / "flowsheet_versions_overview.png"

# Anything below this flow [kg/s] is solver roundoff, not a stream component.
FLOW_FLOOR = 1e-10

# Filter settings (F01H.py, F01R.py); F02H and F02R use F01H's and F01R's.
FILTER_SETTINGS = {"F01H": (0.01, 0.15), "F02H": (0.01, 0.15),
                   "F01R": (0.01, 0.30), "F02R": (0.01, 0.30)}


# ---------------------------------------------------------------- solving
def describe_class(unit, flowsheet_module: str) -> dict:
    """A vessel's PharmaPy class, plus any project subclass on top of it.

    ``name`` is the first PharmaPy class in the MRO, i.e. what the unit is at
    heart (a project subclass is reported as its PharmaPy base).
    ``subclass`` is a project class between the two, if any, and ``mixins``
    the flowsheet mixins that ``with_true_slurry_feed`` adds.
    """
    mro = type(unit).__mro__
    base = next((c for c in mro if c.__module__.startswith("PharmaPy")),
                type(unit))
    own = [c for c in mro[:mro.index(base)]
           if c.__module__ != flowsheet_module]
    mixins = [c.__name__ for c in mro
              if c.__module__ == flowsheet_module
              and c.__name__ != base.__name__ and c not in own]
    return {"name": base.__name__, "module": base.__module__,
            "subclass": ({"name": own[0].__name__, "module": own[0].__module__}
                         if own else None),
            "mixins": [m for m in mixins if m != type(unit).__name__]}


def describe_phases(unit) -> list[str]:
    """Each solid phase's species."""
    phases = list(unit.Phases)
    names = list(phases[0].name_species)
    return ["+".join(n for n, w in zip(names, phase.mass_frac) if w > 0)
            for phase in phases if phase.phase_family == "solid"]


def describe_link(link) -> dict:
    coupling = getattr(link, "coupling", None)
    separator = getattr(coupling, "separator", None)
    out = {"name": getattr(link, "name", None), "source": link.source,
           "sink": link.sink,
           "coupling": type(coupling).__name__,
           "coupling_bases": [c.__name__ for c in type(coupling).__mro__[1:-1]]}
    if separator is not None:
        out["separator"] = {
            "class": type(separator).__name__,
            "module": type(separator).__module__,
            "solids_loss": float(separator.solids_loss),
            "cake_moisture": float(separator.cake_moisture),
        }
    return out


def solve_full() -> dict:
    """Solve full/Coupled/Flowsheet.py and return streams plus classes."""
    from flowsheet_tiers import load
    fs = load("full", "Coupled")

    cv = fs.run_flowsheet()
    names = fs.species_names()

    streams = {}
    for label, entry in fs.stream_table(cv).items():
        streams[label] = {
            "temp": float(entry.temp),
            "liquid": {n: float(v) for n, v in zip(names, entry.liquid)
                       if abs(float(v)) > FLOW_FLOOR},
            "solid": {n: float(v) for n, v in entry.solids.items()
                      if abs(float(v)) > FLOW_FLOOR},
        }
    for label, litres in fs.holdups(cv).items():
        streams[label]["holdup_L"] = float(litres)

    # Dissolution rate constants k_d [um/s] of the units that dissolve.
    dissolution = {"CR02R": fs.CR02R.DISSOLUTION, "D01R": fs.D01R.DISSOLUTION,
                   "D03R": fs.D03R.DISSOLUTION}

    units = {}
    for name, unit in cv.members.items():
        kinetics = getattr(unit, "RxnKinetics", None)
        units[name] = {
            "class": describe_class(unit, fs.__name__),
            "solids": describe_phases(unit),
            "reactions": list(getattr(kinetics, "rxn_list", None) or []),
            "settling": float(fs.settling(unit, fs.UNIT_CRYSTALS[name])),
            "k_d": sorted({float(v[0]) for v in dissolution.get(name, {})
                           .values()}),
        }

    return {
        "streams": streams,
        "units": units,
        "links": [describe_link(link) for link in cv.links],
        "balances": {unit: [list(ins), list(outs)]
                     for unit, (ins, outs) in fs.UNIT_BALANCES.items()},
        "system": {"class": type(cv).__name__,
                   "module": type(cv).__module__,
                   "states": int(cv.solver_state_collection.dim),
                   "integrator": type(cv.integrator).__name__,
                   "time_h": float(cv.result.time[-1]) / 3600.0},
    }


def load_model(key: str, solve: bool = False) -> dict:
    """A model's profile and saved streams, in one dict for the figures."""
    profile = MODELS[key]
    path = HERE / profile["streams"]
    if key == "full" and (solve or not path.exists()):
        raw = solve_full()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(raw, indent=1))
    elif not path.exists():
        raise FileNotFoundError(
            f"{key}: no saved streams at {path}; run {profile['source']} first")
    else:
        raw = json.loads(path.read_text())

    data = {"key": key, "profile": profile, "streams": raw["streams"],
            "units": raw.get("units"), "links": raw.get("links"),
            "system": raw.get("system", {})}
    # Settling (change over the last 10 % of the run), where it was saved.
    if raw.get("units"):
        data["settling"] = {n: u["settling"] for n, u in raw["units"].items()}
    else:
        data["settling"] = raw.get("settling", {})
    return data


# ---------------------------------------------------------------- reporting
def phase_totals(record: dict) -> tuple[float, float]:
    """(liquid, solid) mass flow of a stream [kg/s]."""
    return sum(record["liquid"].values()), sum(record["solid"].values())


def phase_label(record: dict) -> str:
    liquid, solid = phase_totals(record)
    if solid <= 0:
        return "liquid"
    if liquid <= 0:
        return "solid"
    return "wet cake" if solid > liquid else "slurry"


def product_dissolved(data: dict) -> dict[str, float]:
    """The share of D and E (the crystals D03R is there to dissolve) that
    leaves dissolved in the product. Solids passing through are not counted:
    J, which crystallizes in D01R and which D03R has no kinetics for, and
    lite's F."""
    record = data["streams"]["D03R product"]
    out = {}
    for name in D03R_DISSOLVES:
        solid = record["solid"].get(name, 0.0)
        liquid = record["liquid"].get(name, 0.0)
        if liquid + solid > 0:
            out[name] = liquid / (liquid + solid)
    return out


def cr02r_crystallized(data: dict) -> dict[str, float]:
    """Crystal share of each product in CR02R's discharge."""
    record = data["streams"]["CR02R out"]
    out = {}
    for name in ("D", "E", "J"):
        solid = record["solid"].get(name, 0.0)
        liquid = record["liquid"].get(name, 0.0)
        if liquid + solid > 0:
            out[name] = solid / (liquid + solid)
    return out


def percent_list(values: dict) -> str:
    return "  ".join(f"{name} {value:.0%}" for name, value in values.items())


# Wash block -> (cake in, wash cake out, filtrate out).
WASH_STREAMS = {"W02H": ("F01H cake", "W02H cake", "W02H filtrate"),
                "W02R": ("F01R cake", "W02R cake", "W02R filtrate")}


def wash_dissolved(streams: dict, block: str) -> float:
    """Share of the crystals fed to a wash block that leave it dissolved."""
    fed, cake, filtrate = (streams[s] for s in WASH_STREAMS[block])
    crystals_in = sum(fed["solid"].values())
    crystals_out = sum(cake["solid"].values()) + sum(filtrate["solid"].values())
    if crystals_in <= 0:
        return 0.0
    # Roundoff can put the outflow a hair above the inflow.
    return max(0.0, 1.0 - crystals_out / crystals_in)


# What the process is meant to do, checked against the solve.
D03R_DISSOLVES = ("D", "E")
D03R_DISSOLVED_TARGET = 0.95  # "almost completely" dissolved
CR02R_CRYSTALLIZED_RANGE = (0.15, 0.25)  # "about 20 %" of each product
WASH_DISSOLVED_LIMIT = 0.10  # a wash should dissolve very little
SETTLED_LIMIT = 0.01  # change over the last 10 % of the run

# Where each vessel is drawn: the washes' dissolvers sit inside their block.
DRAWN_IN = {"D02H": "W02H", "D02R": "W02R"}


def find_warnings(data: dict) -> dict[str, str]:
    """Unit -> warning, where the solve departs from the intended process."""
    streams = data["streams"]
    out = {}

    low, high = CR02R_CRYSTALLIZED_RANGE
    off = {n: v for n, v in cr02r_crystallized(data).items()
           if not low <= v <= high}
    if off:
        out["CR02R"] = ("CR02R crystallizes " + percent_list(off) + "; the "
                        f"target is ~20 % ({low:.0%}-{high:.0%}). Retune "
                        "CR02R.SOLUBILITY_APELBLAT.")

    short = {n: v for n, v in product_dissolved(data).items()
             if v < D03R_DISSOLVED_TARGET}
    if short:
        out["D03R"] = ("D03R leaves " + percent_list(short) + " dissolved; L "
                       "should dissolve D and E almost completely (retune "
                       "SOLVENT_K_L or L_FLOW).")

    for block in WASH_STREAMS:
        share = wash_dissolved(streams, block)
        if share > WASH_DISSOLVED_LIMIT:
            out[block] = (f"{block} dissolves {share:.0%} of the crystals fed "
                          "to it; a wash should dissolve very little.")

    for name, change in data["settling"].items():
        where = DRAWN_IN.get(name, name)
        if change > SETTLED_LIMIT and where not in out:
            out[where] = (f"{name} not at steady state: still moving "
                          f"{change:.1%} over the last 10 % of the run.")
    return out


def print_summary(data: dict):
    profile = data["profile"]
    print(f"\n=== {data['key']}: {profile['title']}  "
          f"(streams from {profile['source']})")
    if data["units"]:
        print(f"{'unit':<7}{'class':<33}{'module':<36}settling")
        for name, unit in data["units"].items():
            cls = unit["class"]
            sub = cls.get("subclass")
            print(f"{name:<7}{cls['name']:<33}{cls['module']:<36}"
                  f"{unit['settling']:.2%}"
                  + (f"   (as {sub['module']}.{sub['name']})" if sub else ""))
    streams = data["streams"]
    for block in WASH_STREAMS:
        print(f"{block} dissolves {wash_dissolved(streams, block):.2%} of "
              "the crystals fed to it")
    print("CR02R crystallizes " + percent_list(cr02r_crystallized(data)))
    print("Dissolved share in the D03R product: "
          + percent_list(product_dissolved(data)))
    warnings = find_warnings(data)
    print("Warnings:" if warnings else "Warnings: none")
    for text in warnings.values():
        print("  " + text)


# ---------------------------------------------------------------- drawing
# Phase colors are the blue and orange the unit scripts already plot with.
# Phase is never color alone: slurry is a double line and every card names it.
LIQUID_COLOR = "#2a78d6"
SOLID_COLOR = "#eb6834"
RECYCLE_COLOR = "#1f8a4c"  # recycle halo and card edge, always with the word
TEXT_PRIMARY = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID_COLOR = "#e5e4e0"
BOX_FILL = "#f7f6f3"
SURFACE = "#ffffff"
NOTE_FILL = "#fff4d6"  # assumptions
NOTE_EDGE = "#c98a00"
WARN_FILL = "#fdeceb"  # warnings: always with the word WARNING, never colour alone
WARN_EDGE = "#c62f2f"

# Trebuchet MS for text (humanist, ships with Windows, true bold, lining
# figures with a distinct 0/O and 1/l, so F01H reads as F01H) and Consolas
# for code names. Each is a fallback chain: glyphs a face lacks and machines
# without it fall through to DejaVu.
FONT = ["Trebuchet MS", "DejaVu Sans"]
MONO = ["Consolas", "DejaVu Sans Mono"]


def use_fonts():
    import matplotlib as mpl
    mpl.rcParams["font.family"] = FONT
    mpl.rcParams["font.monospace"] = MONO


BOX_W, BOX_H = 3.2, 2.7
CARD_W, CARD_H = 3.0, 1.22
ROW_1, ROW_2 = 8.9, 2.7  # y of each row's centre
COLUMNS = (3.5, 10.0, 16.5, 23.0, 29.5)  # x of each column's centre
X_MAX = 32.0
Y_TOP = 13.1

ROLES = {
    "CR01H": "reactive crystallizer",
    "CR02H": "reactive crystallizer, A push",
    "F01H": "filter",
    "W02H": "wash: D02H dissolver (H) + F02H filter",
    "D01H": "dissolver (H)",
    "CR02R": "reactive crystallizer, R02R's reactions",
    "D01R": "antisolvent crystallizer (B); G + B -> 2 H, jacketed",
    "F01R": "filter",
    "W02R": "wash: D02R dissolver (B) + F02R filter",
    "D03R": "dissolver (L)",
}

# Wash block -> (its dissolver vessel, its filter link).
WASH_BLOCKS = {"W02H": ("D02H", "F02H"), "W02R": ("D02R", "F02R")}


def tint(color: str, amount: float) -> tuple:
    """``color`` mixed with white; ``amount`` 1 is the full color."""
    from matplotlib.colors import to_rgb
    return tuple(amount * c + (1 - amount) for c in to_rgb(color))


def pipe(ax, points, phase, head=True, recycle=False, dashed=False):
    """A stream through ``points``: one blue line for liquid, blue and orange
    side by side for anything carrying crystals. Turns must be right angles.
    A recycle gets a green halo; dashed means bookkept, not wired."""
    points = np.asarray(points, dtype=float)
    style = (0, (5, 3)) if dashed else "-"
    if recycle:
        ax.plot(*points.T, color=tint(RECYCLE_COLOR, 0.35), lw=9, zorder=1,
                solid_capstyle="butt", solid_joinstyle="miter")
    if phase == "liquid":
        ax.plot(*points.T, color=LIQUID_COLOR, lw=2.2, zorder=2, ls=style,
                solid_joinstyle="round")
        head_color = LIQUID_COLOR
    else:
        steps = np.diff(points, axis=0)
        normals = np.column_stack((-steps[:, 1], steps[:, 0]))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        # Each vertex moves along both neighbouring normals, which keeps the
        # two lines parallel through a right-angle turn.
        offsets = np.vstack((normals[:1], normals[:-1] + normals[1:],
                             normals[-1:])) * 0.055
        ax.plot(*(points + offsets).T, color=LIQUID_COLOR, lw=2.2, zorder=2,
                ls=style, solid_capstyle="butt")
        ax.plot(*(points - offsets).T, color=SOLID_COLOR, lw=2.2, zorder=2,
                ls=style, solid_capstyle="butt")
        head_color = TEXT_PRIMARY
    if head:
        ax.annotate("", xy=points[-1], xytext=points[-2], zorder=3,
                    arrowprops=dict(arrowstyle="-|>", color=head_color, lw=0,
                                    mutation_scale=17, shrinkA=0, shrinkB=0))


def card(ax, streams, label, x, y, recycle=False, drawn=None,
         tag="RECYCLE"):
    """A stream's card, lower-left corner at (x, y): name, phase split, content."""
    from matplotlib.patches import Rectangle

    if drawn is not None:
        drawn.add(label)
    record = streams[label]
    liquid, solid = phase_totals(record)
    total = liquid + solid

    ax.add_patch(Rectangle((x, y), CARD_W, CARD_H, fc=SURFACE,
                           ec=RECYCLE_COLOR if recycle else GRID_COLOR,
                           lw=1.8 if recycle else 1, zorder=4))
    left, top = x + 0.08, y + CARD_H
    ax.text(left, top - 0.17, label, fontsize=9.5, weight="bold",
            color=TEXT_PRIMARY, va="center", zorder=5)
    if recycle:
        ax.text(x + CARD_W - 0.08, top - 0.17, tag, fontsize=7.5,
                weight="bold", color=RECYCLE_COLOR, va="center", ha="right",
                zorder=5)
    ax.text(left, top - 0.40,
            f"{phase_label(record)} · {total * 1e3:.3g} g/s · "
            f"{record['temp']:.0f} K",
            fontsize=8.5, color=TEXT_MUTED, va="center", zorder=5)

    # Phase split by mass, with a small surface gap between the two fills.
    bar_w = CARD_W - 0.16
    gap = 0.03 if liquid > 0 and solid > 0 else 0.0
    liquid_w = (bar_w - gap) * liquid / total if total > 0 else 0.0
    solid_w = (bar_w - gap) * solid / total if total > 0 else 0.0
    ax.add_patch(Rectangle((left, top - 0.63), liquid_w, 0.09,
                           fc=LIQUID_COLOR, lw=0, zorder=5))
    ax.add_patch(Rectangle((left + liquid_w + gap, top - 0.63), solid_w, 0.09,
                           fc=SOLID_COLOR, lw=0, zorder=5))

    def contents(flows, limit=5):
        ranked = sorted(flows.items(), key=lambda item: -item[1])
        shown = [f"{n} {v * 1e3:.2g}" for n, v in ranked[:limit]
                 if v > 0.005 * sum(flows.values())]
        return "  ".join(shown) if shown else "-"

    ax.text(left, top - 0.81, "liq  " + contents(record["liquid"]),
            fontsize=8.5, color=TEXT_PRIMARY, va="center", zorder=5)
    ax.text(left, top - 1.03, "sol  " + contents(record["solid"]),
            fontsize=8.5, color=TEXT_PRIMARY, va="center", zorder=5)


def badge(ax, kind, x_right, y):
    """The solids-model pill, right edge at ``x_right``: label always shown."""
    label, color = SOLIDS_KINDS[kind]
    ax.text(x_right, y, label, fontsize=8, weight="bold", color=SURFACE,
            va="center", ha="right", zorder=6,
            bbox=dict(fc=color, ec=color, boxstyle="round,pad=0.25"))


def box(ax, name, x, y, section, lines, facts, dashed=False, kind=None):
    """A unit centred on (x, y). Dashed means it holds no states of its own.

    ``section`` heads ``lines`` ("class" or "solids"); each line is
    (text, style) with style "class" (bold mono), "module" (small mono) or
    "text" (plain)."""
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch(
        (x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
        boxstyle="round,pad=0,rounding_size=0.08",
        fc=SURFACE if dashed else BOX_FILL, ec=TEXT_MUTED, lw=1.3,
        ls=(0, (4, 2)) if dashed else "-", zorder=3))
    left = x - BOX_W / 2 + 0.12
    top = y + BOX_H / 2

    def line(offset, text, **style):
        style = {"fontsize": 8.6, "color": TEXT_PRIMARY, "va": "center",
                 "zorder": 5, **style}
        ax.text(left, top - offset, text, **style)

    line(0.24, name, fontsize=14, weight="bold")
    if kind:
        badge(ax, kind, x + BOX_W / 2 - 0.14, top - 0.25)
    line(0.53, ROLES[name], fontsize=8.5, color=TEXT_MUTED)
    line(0.84, section, fontsize=7.5, color=TEXT_MUTED)
    offset = 1.03
    for text, style in lines:
        if style == "class":
            line(offset, text, weight="bold", family="monospace")
        elif style == "module":
            line(offset, text, fontsize=7.5, color=TEXT_MUTED,
                 family="monospace")
        else:
            line(offset, text)
        offset += 0.2
    offset += 0.08
    for fact in facts:
        line(offset, fact, weight="bold" if fact.startswith(
            ("product", "crystallized")) else "normal")
        offset += 0.25


def class_lines_of(unit: dict) -> list[tuple[str, str]]:
    cls = unit["class"]
    lines = [(cls["name"], "class"), (cls["module"], "module")]
    if cls.get("subclass"):
        sub = cls["subclass"]
        lines.append((f"run as {sub['module']}.{sub['name']}", "module"))
    if cls["mixins"]:
        lines.append(("+ " + ", ".join(cls["mixins"]), "module"))
    return lines


def vessel_box(ax, data, name, x, y, extra=()):
    kind, model_lines = data["profile"]["units"][name]
    if data["units"]:
        # The full model: the class read from the solved object.
        unit = data["units"][name]
        solids = unit["solids"]
        if len(solids) > 1:
            holds = (f"holds: liquid + {len(solids)} solid phases "
                     + " | ".join(solids))
        elif solids:
            holds = f"holds: liquid + solid {solids[0]}"
        else:
            holds = "holds: liquid only"
        facts = [holds]
        reactions = unit["reactions"]
        if len(reactions) > 1:
            facts.append("F + A + I + G → D / E / J + H")
        elif reactions:
            facts.append(reactions[0].replace("-->", "→"))
        if unit.get("k_d"):
            facts.append("dissolution k_d "
                         + ", ".join(f"{k:g}" for k in unit["k_d"]) + " µm/s")
        box(ax, name, x, y, "class", class_lines_of(unit),
            facts + list(extra), kind=kind)
    else:
        box(ax, name, x, y, "solids model",
            [(text, "text") for text in model_lines], list(extra), kind=kind)


def filter_box(ax, data, name, x, y):
    """A filter: no vessel, only an algebraic step inside a link."""
    link = next((item for item in data["links"] or []
                 if item["name"] == name), None)
    if link:
        separator = link["separator"]
        loss, moisture = separator["solids_loss"], separator["cake_moisture"]
        lines = [(link["coupling"], "class"),
                 ("link coupling, no states", "module"),
                 (f"settings: {separator['class']}", "module")]
        route = f"{link['source']} → {link['sink']} link"
    else:
        loss, moisture = FILTER_SETTINGS[name]
        lines = [("steady-state split", "text"),
                 ("inside the link, no states", "text"),
                 (f"settings: {name}.build_filter", "module")]
        route = "evaluated in the link"
    box(ax, name, x, y, "model", lines,
        [route, f"solids loss {loss:.0%}, cake LOD {moisture:.0%}"],
        dashed=True)


def wash_box(ax, data, block, x, y):
    """A wash block: its dissolver vessel and its filter link, as one box."""
    vessel, filter_name = WASH_BLOCKS[block]
    kind, model_lines = data["profile"]["units"][vessel]
    loss, moisture = FILTER_SETTINGS[filter_name]
    if data["units"]:
        unit = data["units"][vessel]
        cls = unit["class"]
        lines = [(f"{vessel} {cls['name']}", "class"),
                 (cls["module"], "module")]
        if cls["mixins"]:
            lines.append(("+ " + ", ".join(cls["mixins"]), "module"))
        link = next(item for item in data["links"]
                    if item["name"] == filter_name)
        lines.append((f"{filter_name} {link['coupling']}", "class"))
        section = "class"
    else:
        lines = [(f"{vessel}: {model_lines[0]}", "text")]
        lines += [(f"      {text}", "text") for text in model_lines[1:]]
        lines.append((f"{filter_name}: split in the link", "text"))
        section = "solids model"
    lines.append((f"link: solids loss {loss:.0%}, cake LOD {moisture:.0%}",
                  "module"))
    facts = [f"product: dissolves "
             f"{wash_dissolved(data['streams'], block):.1%} of crystals fed"]
    box(ax, block, x, y, section, lines, facts, kind=kind)


def note(ax, x, y, text, warn=False, **style):
    style = {"fontsize": 8.8, "color": TEXT_PRIMARY, "va": "center",
             "ha": "center", "zorder": 6,
             "bbox": dict(fc=WARN_FILL if warn else NOTE_FILL,
                          ec=WARN_EDGE if warn else NOTE_EDGE,
                          lw=1.2 if warn else 0.8,
                          boxstyle="round,pad=0.3"), **style}
    ax.text(x, y, text, **style)


def script_line(script) -> str:
    path, coupling, solver, runtime, states = script
    return f"{path}  ({coupling}, {solver}, {runtime}, {states} states)"


def draw_map(data: dict):
    """The flowsheet: units with their solids models, streams with phases."""
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D

    profile = data["profile"]
    streams = data["streams"]
    recycle = profile["recycle"]
    warnings = find_warnings(data)
    drawn: set[str] = set()

    # The panels under the map set how tall the figure is.
    def wrapped(text, width=112):
        return textwrap.fill(text, width, subsequent_indent="      ")

    def panel_height(lines):
        return sum(0.25 * (wrapped(t).count("\n") + 1) + 0.12 for t in lines)

    left_lines = [f"M{i}  {t}" for i, t in enumerate(profile["changes"], 1)]
    shared_lines = [f"S{i}  {t}" for i, t in enumerate(SHARED_ASSUMPTIONS, 1)]
    bottom = min(-5.5, -1.95 - max(panel_height(left_lines),
                                   panel_height(shared_lines) + 0.9
                                   + panel_height(list(warnings.values())
                                                  or ["none"])) - 0.2)
    height = 16.4 * (Y_TOP - bottom) / (13.1 + 5.5)
    fig, ax = plt.subplots(figsize=(27.5, height))
    fig.patch.set_facecolor(SURFACE)
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(bottom, Y_TOP)
    ax.axis("off")

    c1, c2, c3, c4, c5 = COLUMNS
    half_w, half_h = BOX_W / 2, BOX_H / 2
    top_1, bottom_1 = ROW_1 + half_h, ROW_1 - half_h
    top_2, bottom_2 = ROW_2 + half_h, ROW_2 - half_h
    top_cards, low_cards = 11.1, -0.35
    above_row_2 = ROW_2 + 0.2
    mid_cards, feed_row_2 = 6.05, 4.35
    route_y = 5.75

    def put(label, x, y, **kw):
        card(ax, streams, label, x, y, drawn=drawn, **kw)

    def phase_of(label):
        return phase_label(streams[label])

    def gap_card(label, column, y):
        """A card above the pipe from ``column`` to the next column."""
        put(label, column + half_w + 0.15, y)

    def centred_card(label, column, y, **kw):
        put(label, column - CARD_W / 2, y, **kw)

    def across(column, label, row):
        """The pipe from ``column`` to the next column, with its card."""
        nxt = COLUMNS[COLUMNS.index(column) + 1]
        pipe(ax, [(column + half_w, row), (nxt - half_w, row)],
             phase_of(label))
        gap_card(label, column, row + 0.2)

    vessel_box(ax, data, "CR01H", c1, ROW_1)
    vessel_box(ax, data, "CR02H", c2, ROW_1)
    filter_box(ax, data, "F01H", c3, ROW_1)
    wash_box(ax, data, "W02H", c4, ROW_1)
    vessel_box(ax, data, "D01H", c5, ROW_1)
    vessel_box(ax, data, "CR02R", c1, ROW_2,
               ["crystallized  " + percent_list(cr02r_crystallized(data))])
    vessel_box(ax, data, "D01R", c2, ROW_2)
    filter_box(ax, data, "F01R", c3, ROW_2)
    wash_box(ax, data, "W02R", c4, ROW_2)
    vessel_box(ax, data, "D03R", c5, ROW_2,
               ["product dissolved  "
                + percent_list(product_dissolved(data))])

    # A tag on each unit with a warning (bottom right); the text is below.
    tags = {name: f"W{i}" for i, name in enumerate(warnings, start=1)}
    centres = {"CR01H": (c1, ROW_1), "CR02H": (c2, ROW_1), "F01H": (c3, ROW_1),
               "W02H": (c4, ROW_1), "D01H": (c5, ROW_1), "CR02R": (c1, ROW_2),
               "D01R": (c2, ROW_2), "F01R": (c3, ROW_2), "W02R": (c4, ROW_2),
               "D03R": (c5, ROW_2)}
    for name, tag in tags.items():
        x, y = centres[name]
        note(ax, x + half_w - 0.62, y - half_h + 0.22, f"WARNING {tag}",
             warn=True, fontsize=8.5, weight="bold", color=WARN_EDGE)

    # ---- row 1
    if recycle:
        put("Feed A makeup", 0.25, top_cards)
    else:
        put("Feed A", 0.25, top_cards)
    put("Feed C", 3.4, top_cards)
    pipe(ax, [(2.6, top_cards), (2.6, top_1)], "liquid")
    pipe(ax, [(4.4, top_cards), (4.4, top_1)], "liquid")
    across(c1, "CR01H out", ROW_1)

    centred_card("A push", c2, top_cards)
    pipe(ax, [(c2, top_cards), (c2, top_1)], "liquid")
    across(c2, "CR02H out", ROW_1)

    pipe(ax, [(c3, bottom_1), (c3, mid_cards + CARD_H)],
         phase_of("Filtrate 1"))
    centred_card("Filtrate 1", c3, mid_cards)
    across(c3, "F01H cake", ROW_1)

    wash_h = ("W02H wash H makeup" if "W02H wash H makeup" in streams
              else "W02H wash H")
    centred_card(wash_h, c4, top_cards)
    pipe(ax, [(c4, top_cards), (c4, top_1)], "liquid")
    pipe(ax, [(c4, bottom_1), (c4, mid_cards + CARD_H)],
         phase_of("W02H filtrate"))
    centred_card("W02H filtrate", c4, mid_cards)
    across(c4, "W02H cake", ROW_1)

    centred_card("Feed H", c5, top_cards)
    pipe(ax, [(c5, top_cards), (c5, top_1)], "liquid")
    pipe(ax, [(c5, bottom_1), (c5, mid_cards + CARD_H)], phase_of("D01H out"))
    centred_card("D01H out", c5, mid_cards)

    # ---- D01H -> CR02R: the slurry passes on; CR02R dissolves the F.
    # The route runs under the filtrate cards, then down into CR02R.
    pill_x = 9.2
    pipe(ax, [(c5, mid_cards), (c5, route_y), (pill_x + 2.0, route_y)],
         phase_of("D01H out"), head=False)
    pipe(ax, [(pill_x - 2.0, route_y), (4.4, route_y), (4.4, top_2)],
         phase_of("D01H out"))
    note(ax, pill_x, route_y, profile["cr02r_link"])

    # ---- row 2
    put("CR02R makeup", 0.25, feed_row_2)
    pipe(ax, [(2.4, feed_row_2), (2.4, top_2)], "liquid")
    pipe(ax, [(c1 + half_w, ROW_2), (c2 - half_w, ROW_2)],
         phase_of("CR02R out"))
    gap_card("CR02R out", c1, above_row_2)

    centred_card("Feed B", c2, low_cards)
    pipe(ax, [(c2, low_cards + CARD_H), (c2, bottom_2)], "liquid")
    across(c2, "D01R out", ROW_2)

    pipe(ax, [(c3, bottom_2), (c3, low_cards + CARD_H)],
         phase_of("Filtrate 2"))
    centred_card("Filtrate 2", c3, low_cards)
    across(c3, "F01R cake", ROW_2)

    wash_b = ("W02R wash B makeup" if "W02R wash B makeup" in streams
              else "W02R wash B")
    centred_card(wash_b, c4, feed_row_2)
    pipe(ax, [(c4, feed_row_2), (c4, top_2)], "liquid")
    pipe(ax, [(c4, bottom_2), (c4, low_cards + CARD_H)],
         phase_of("W02R filtrate"))
    centred_card("W02R filtrate", c4, low_cards)
    across(c4, "W02R cake", ROW_2)

    centred_card("Feed L", c5, feed_row_2)
    pipe(ax, [(c5, feed_row_2), (c5, top_2)], "liquid")
    pipe(ax, [(c5, bottom_2), (c5, low_cards + CARD_H)],
         phase_of("D03R product"))
    centred_card("D03R product", c5, low_cards)

    # ---- recycle layer
    if recycle:
        card_mid = mid_cards + CARD_H / 2
        # Filtrate 1 splits: the recycle goes back to CR01H (wired, one
        # tear), the purge leaves.
        rec_y = mid_cards + 0.3
        pipe(ax, [(c3 - CARD_W / 2, rec_y), (c1, rec_y), (c1, bottom_1)],
             "liquid", recycle=True)
        put("Filtrate 1 recycle", 5.3, rec_y + 0.15, recycle=True)
        purge_x = c3 + CARD_W / 2 + 0.4
        pipe(ax, [(c3 + CARD_W / 2, card_mid), (purge_x, card_mid)],
             phase_of("Filtrate 1 purge"))
        put("Filtrate 1 purge", purge_x, mid_cards)

        # The wash filtrates split after the filter into an A+B stream and
        # an H+rest stream. With the wash recycles, W02H's H+rest and
        # W02R's A+B go back to their own wash inlet (wired, one tear each;
        # the card says so) and the other part leaves; without them both
        # leave (bookkept).
        # W02H's pair sits a little higher, clear of the D01H -> CR02R route.
        for block, column, filt_y, lift in (("W02H", c4, mid_cards, 0.45),
                                            ("W02R", c4, low_cards, 0.0)):
            split_x = column + CARD_W / 2 + 0.3
            mid = filt_y + CARD_H / 2
            filt_y += lift
            for part, dy in (("A+B", CARD_H / 2 + 0.06),
                             ("H+rest", -CARD_H / 2 - 0.06)):
                label = f"{block} filtrate {part}"
                back = f"{label} recycle"
                looped = label not in streams and back in streams
                if looped:
                    label = back
                pipe(ax, [(column + CARD_W / 2, mid),
                          (split_x - 0.15, mid),
                          (split_x - 0.15, mid + lift + dy),
                          (split_x, mid + lift + dy)], phase_of(label),
                     recycle=looped)
                put(label, split_x, filt_y + dy, recycle=looped,
                    **({"tag": "TO WASH"} if looped else {}))

    # ---- title and header
    title = (f"{profile['title']}: D03R product is "
             + percent_list(product_dissolved(data)) + " dissolved")
    fig.suptitle(title, fontsize=17, weight="bold", color=TEXT_PRIMARY,
                 x=0.012, ha="left", y=1 - 0.2 / height)
    ax.text(0.25, 12.88,
            f"{profile['summary']} Flows at t = 16 h from "
            f"{profile['source']}; card contents in g/s."
            + (" Classes read from the solved objects." if data["units"]
               else ""),
            fontsize=10.5, color=TEXT_MUTED, va="center")
    ax.text(0.25, 12.55, "Solved by:  " + "   ·   ".join(
        script_line(s) for s in profile["scripts"]),
            fontsize=9.5, color=TEXT_PRIMARY, va="center")

    handles = [
        Line2D([], [], color=LIQUID_COLOR, lw=2.6),
        (Line2D([], [], color=LIQUID_COLOR, lw=2.2),
         Line2D([], [], color=SOLID_COLOR, lw=2.2)),
        Line2D([], [], color=TEXT_MUTED, lw=1.3, ls=(0, (4, 2))),
        Line2D([], [], color=TEXT_MUTED, lw=1.3),
    ]
    labels = ["Liquid stream", "Slurry or wet cake (blue + orange lines)",
              "Dashed box: algebraic step in a link, no states",
              "Solid box: vessel with its own states"]
    if recycle:
        handles.append((Line2D([], [], color=tint(RECYCLE_COLOR, 0.35), lw=9),
                        Line2D([], [], color=LIQUID_COLOR, lw=2.2)))
        labels.append("Recycle (green halo); dashed: bookkept, not wired")
    ax.legend(handles, labels,
              handler_map={tuple: HandlerTuple(ndivide=1, pad=0)},
              loc="upper left", bbox_to_anchor=(0.1, -0.55),
              bbox_transform=ax.transData, ncol=len(handles), frameon=False,
              fontsize=10.5)

    # ---- assumptions and warnings
    def panel(x, y, title, lines, warn=False):
        ax.text(x, y, title, fontsize=11.5, weight="bold", va="top",
                color=WARN_EDGE if warn else TEXT_PRIMARY)
        y -= 0.45
        for text in lines:
            block = wrapped(text)
            ax.text(x, y, block, fontsize=10, va="top", color=TEXT_PRIMARY,
                    linespacing=1.3)
            y -= 0.25 * (block.count("\n") + 1) + 0.12
        return y

    panel(0.25, -1.5, "What this model assumes", left_lines)
    y = panel(16.25, -1.5, "Shared by every model", shared_lines)
    panel(16.25, y - 0.3, "WARNINGS" if warnings else "Warnings: none",
          [f"{tags[name]}  {text}" for name, text in warnings.items()],
          warn=bool(warnings))
    fig.subplots_adjust(left=0.01, right=0.995, top=1 - 0.55 / height,
                        bottom=0.005)

    # Streams saved but not drawn, or drawn but not saved, mean the layout
    # no longer matches the model.
    # A wash-loop purge is not drawn: the cards show the final time, when it
    # is empty; a non-empty one is still reported here.
    missing = sorted(label for label in set(streams) - drawn
                     if not (label.startswith(("W02H filtrate", "W02R filtrate"))
                             and label.endswith(" purge")
                             and sum(phase_totals(streams[label])) < 1e-9))
    if missing:
        print(f"  MAP WARNING: saved streams not drawn: {', '.join(missing)}")
    return fig


def draw_table(data: dict):
    """Every stream by species and phase, shaded by flow on a log scale."""
    import matplotlib.pyplot as plt

    streams = data["streams"]
    liquids = sorted({n for s in streams.values() for n in s["liquid"]})
    solids = sorted({n for s in streams.values() for n in s["solid"]})
    columns = (["Stream", "Phase", "T [K]", "Total", "L/s", "Holdup [L]"]
               + [f"{n} (l)" for n in liquids] + [f"{n} (s)" for n in solids])

    def shade(color, value):
        """Tint a color by flow: 0.001 g/s faint, 10 g/s strongest."""
        level = np.clip((np.log10(value * 1e3) + 3.0) / 4.0, 0.0, 1.0)
        return tint(color, 0.08 + 0.55 * level)

    def cell(value):
        return f"{value * 1e3:.3g}" if value > 5e-7 else ""

    rows, colors = [], []
    for label, record in streams.items():
        liquid = [record["liquid"].get(n, 0.0) for n in liquids]
        solid = [record["solid"].get(n, 0.0) for n in solids]
        rows.append([label, phase_label(record), f"{record['temp']:.0f}",
                     f"{sum(phase_totals(record)) * 1e3:.3g}",
                     "" if is_cake(label) else f"{record_volume(record):.3g}",
                     (f"{record['holdup_L']:.3g}" if "holdup_L" in record
                      else "")]
                    + [cell(v) for v in liquid + solid])
        colors.append(
            [SURFACE] * 6
            + [shade(LIQUID_COLOR, v) if v > 5e-7 else SURFACE for v in liquid]
            + [shade(SOLID_COLOR, v) if v > 5e-7 else SURFACE for v in solid])

    fig, ax = plt.subplots(figsize=(17, 0.34 * len(rows) + 0.7))
    ax.axis("off")
    first = [0.13, 0.065, 0.045, 0.05, 0.05, 0.055]
    other = (1.0 - sum(first)) / (len(columns) - len(first))
    table = ax.table(cellText=rows, cellColours=colors, colLabels=columns,
                     colWidths=first + [other] * (len(columns) - len(first)),
                     cellLoc="right", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.55)
    for (row, col), cell_obj in table.get_celld().items():
        cell_obj.set_edgecolor(GRID_COLOR)
        if col < 2:
            cell_obj.set_text_props(ha="left")
        if row == 0:
            cell_obj.set_text_props(weight="bold")
            cell_obj.set_facecolor("#f0efec")
    ax.set_title(f"{data['profile']['title']}: stream table [g/s; L/s at the "
                 "steady-state density; vessel holdup in L]. Blue is "
                 "dissolved (l), orange is crystals (s); darker means more "
                 "flow", fontsize=13, weight="bold", loc="left", pad=10)
    fig.tight_layout()
    return fig


def draw_overview(datas: dict):
    """Every model in one figure: each vessel's solids model, recycle, and
    the scripts (coupling, solver, run time) that solve it."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    keys = list(MODELS)
    row_h = 1.0
    name_w, cell_w, gap = 4.6, 2.15, 0.06
    recycle_x = name_w + len(VESSELS) * cell_w + 0.2
    result_x = recycle_x + 1.35
    scripts_x = result_x + 2.6
    width = scripts_x + 9.4
    height = (len(keys) + 2.3) * row_h

    fig, ax = plt.subplots(figsize=(width * 0.92, height * 0.92))
    fig.patch.set_facecolor(SURFACE)
    ax.set_xlim(0, width)
    ax.set_ylim(-(len(keys) + 1.0) * row_h, 1.3 * row_h)
    ax.axis("off")

    ax.text(0.05, 1.0, "Flowsheet models: what each one assumes",
            fontsize=16, weight="bold", color=TEXT_PRIMARY, va="center")
    ax.text(0.05, 0.6, "One row per model (plant and assumptions); scripts "
            "that only change the solver or the coupling share a row. "
            "Filters F01H, F02H, F01R, F02R are steady-state splits in "
            "every model.", fontsize=10, color=TEXT_MUTED, va="center")

    header_y = 0.0
    for text, x in (("Model", 0.05), ("Recycle", recycle_x),
                    ("D03R dissolved", result_x),
                    ("Solved by (coupling, solver, 16 h run time)", scripts_x)):
        ax.text(x, header_y, text, fontsize=10, weight="bold",
                color=TEXT_PRIMARY, va="center")
    for i, vessel in enumerate(VESSELS):
        ax.text(name_w + i * cell_w + cell_w / 2, header_y, vessel,
                fontsize=10, weight="bold", color=TEXT_PRIMARY,
                va="center", ha="center")

    for r, key in enumerate(keys):
        profile = MODELS[key]
        y = -(r + 1) * row_h
        ax.plot([0, width], [y + row_h / 2] * 2, color=GRID_COLOR, lw=1)
        ax.text(0.05, y + 0.14, key, fontsize=11, weight="bold",
                family="monospace", color=TEXT_PRIMARY, va="center")
        ax.text(0.05, y - 0.16, textwrap.shorten(
            profile["title"].split(": ", 1)[-1], 46),
                fontsize=8.5, color=TEXT_MUTED, va="center")
        for i, vessel in enumerate(VESSELS):
            kind, lines = profile["units"][vessel]
            label, color = SOLIDS_KINDS[kind]
            x0 = name_w + i * cell_w + gap
            w = cell_w - 2 * gap
            ax.add_patch(Rectangle((x0, y - 0.4), w, 0.8, fc=tint(color, 0.14),
                                   ec="none", zorder=2))
            ax.add_patch(Rectangle((x0, y - 0.4), 0.09, 0.8, fc=color,
                                   ec="none", zorder=3))
            ax.text(x0 + 0.17, y + 0.2, label, fontsize=8.3, weight="bold",
                    color=TEXT_PRIMARY, va="center", zorder=4)
            for j, text in enumerate(lines[:2]):
                ax.text(x0 + 0.17, y - 0.04 - 0.2 * j,
                        textwrap.shorten(text, 38), fontsize=7.2,
                        color=TEXT_MUTED, va="center", zorder=4)
        ax.text(recycle_x, y, "yes" if profile["recycle"] else "—",
                fontsize=10, weight="bold" if profile["recycle"] else "normal",
                color=RECYCLE_COLOR if profile["recycle"] else TEXT_MUTED,
                va="center")
        data = datas.get(key)
        result = percent_list(product_dissolved(data)) if data else "no results"
        ax.text(result_x, y, result, fontsize=9.5, color=TEXT_PRIMARY,
                va="center")
        scripts = profile["scripts"]
        for j, (path, coupling, solver, runtime, states) in enumerate(scripts):
            yy = y + 0.3 - j * (0.6 / max(len(scripts) - 1, 1)) \
                if len(scripts) > 1 else y
            ax.text(scripts_x, yy, path, fontsize=8.3, family="monospace",
                    color=TEXT_PRIMARY, va="center")
            ax.text(scripts_x + 4.6, yy,
                    f"{coupling}, {solver}, {runtime}", fontsize=8.3,
                    color=TEXT_MUTED, va="center")
    ax.plot([0, width], [-(len(keys) + 0.5) * row_h] * 2, color=GRID_COLOR,
            lw=1)
    legend = "   ".join(f"{label}" for label, _ in SOLIDS_KINDS.values())
    ax.text(0.05, -(len(keys) + 0.8) * row_h,
            "Solids models: " + legend + ".   PB: finite-volume population "
            "balance.  DirectTransfer: a feed solid turned into liquid at a "
            "rate limited by solubility.  Pass-through: zero kinetics.",
            fontsize=9, color=TEXT_MUTED, va="center")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    return fig


def save_figure(fig, png_path: Path, **kwargs):
    """Save ``fig`` as PNG, plus SVG and PDF that keep text as text.

    SVG writes each label as a <text> element in its font (svg.fonttype
    "none"); PDF embeds the TrueType fonts (pdf.fonttype 42), so the text
    stays selectable and editable rather than becoming outlines.
    """
    import matplotlib as mpl

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=130, **kwargs)
    with mpl.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        fig.savefig(png_path.with_suffix(".svg"), **kwargs)
        fig.savefig(png_path.with_suffix(".pdf"), **kwargs)
    # SVG collapses runs of spaces unless told not to; the cards use double
    # spaces between species.
    svg = png_path.with_suffix(".svg")
    svg.write_text(svg.read_text(encoding="utf-8").replace(
        "<svg ", '<svg xml:space="preserve" style="white-space: pre" ', 1),
        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", action="append", choices=list(MODELS),
                        help="draw only this model (repeatable); default all")
    parser.add_argument("--solve", action="store_true",
                        help="re-solve the full model's classes and streams")
    parser.add_argument("--no-overview", action="store_true",
                        help="skip the overview figure")
    parser.add_argument("--no-show", action="store_true",
                        help="save the figures without opening windows")
    args = parser.parse_args()

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    use_fonts()

    datas = {}
    for key in MODELS:
        try:
            datas[key] = load_model(key, solve=args.solve and key == "full")
        except FileNotFoundError as error:
            print(f"Skipping {error}")

    for key in args.model or list(MODELS):
        if key not in datas:
            continue
        data = datas[key]
        print_summary(data)
        out = HERE / data["profile"]["out"]
        save_figure(draw_map(data), out / "flowsheet_map.png")
        save_figure(draw_table(data), out / "flowsheet_stream_table.png",
                    bbox_inches="tight")
        print(f"  saved to {out}")
        if args.no_show:
            plt.close("all")

    if not args.no_overview:
        save_figure(draw_overview(datas), OVERVIEW_PATH)
        print(f"\nOverview saved to {OVERVIEW_PATH}")

    if not args.no_show:
        plt.show()
