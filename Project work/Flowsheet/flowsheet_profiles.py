"""What each flowsheet model assumes, for ``flowsheet_visual.py``.

One entry per distinct *model* (plant and assumptions), not per script:
scripts that solve the same model with another solver (CVode / IDA,
iterated / algebraic links) or another coupling (Coupled / Sequential) are
listed under that model's ``scripts``.

Everything here is typed in from the scripts' docstrings and
``FLOWSHEET_VERSIONS.md``; the stream flows come from each model's saved
results (``streams``). When a script changes its assumptions, update its
entry here. ``flowsheet_visual.py`` warns when a model's saved streams do
not match the streams its map draws, which catches structural changes
(a new recycle, a renamed stream) but not a changed setting.

Paths are relative to ``Project work/Flowsheet``.
"""

from __future__ import annotations

# ---------------------------------------------------------------- solids models
# What a vessel's solid phases are. Every badge carries its label, so the
# colour is never the only cue. The two phase colours of the map (liquid
# blue, solid orange) and the recycle green are kept out of this set.
SOLIDS_KINDS = {
    "pb": ("population balance", "#6a4fb3"),
    "mom": ("moments mu0-mu3", "#b0357a"),
    "pb_dt": ("PB + DirectTransfer", "#8a5a2b"),
    "dt": ("DirectTransfer", "#00737a"),
    "mass": ("mass solid", "#a68a00"),
    "pass": ("pass-through", "#6b6a66"),
}

VESSELS = ("CR01H", "CR02H", "D02H", "D01H", "CR02R", "D01R", "D02R", "D03R")

# Assumptions every model shares (the A-numbers of the original map).
SHARED_ASSUMPTIONS = [
    "F01H, F02H, F01R and F02R are steady-state splits evaluated inside the "
    "links (ContinuousFilter settings, no holdup), not vessels. F02H and "
    "F02R use the settings of F01H and F01R.",
    "The solubility S0 of D02H and D01H is fixed at CR02H's design mother "
    "liquor (CAKE_LIQUID_DESIGN).",
    "CR02R's Apelblat solubilities are made up: F's is high so its crystals "
    "dissolve, and D's, E's and J's are set so ~20 % of each crystallizes "
    "there. The rest crystallizes in D01R, where B lowers all three "
    "solubilities.",
    "W02H and W02R are each two unit ops, a dissolver vessel (D02H, D02R) "
    "and a filter link (F02H, F02R), drawn as one block.",
    "D03R dissolves only D and E (D03R.DISSOLVING_SPECIES), so the J crystals "
    "D01R makes pass through it and leave as solid in the product. The "
    "dissolved shares quoted for the product are D's and E's.",
]

LINK_DISSOLVES = (
    "A solid the next unit has no phase for dissolves inside the link, "
    "conserving mass: CR02R's leftover F crystals into D01R, and the J "
    "crystals in the F01R cake into D02R. Both are trace flows.")
D02R_PASSES = (
    "D02R's crystals pass through unchanged (no nucleation, growth or "
    "dissolution): in ~55 mol/L B, c_sat ~1e-7 mol/L, so the wash could "
    "dissolve ~5e-11 mol/s at most.")

RECYCLE_ASSUMPTIONS = [
    "Filtrate 1 -> CR01H (wired, one tear): Filtrate 1 returns unaltered "
    "(A, B, a trace of C, F; its fines counted as F) through the Feed A "
    "inlet; the fresh Feed A makeup buys only the A and B the recycle does "
    "not bring. At start-up the share that would exceed Feed A is purged.",
    "Wash loops (wired, one tear each): W02H's H+rest filtrate returns to "
    "D02H's wash inlet, the fresh wash H buying only the H it lacks; W02R's "
    "A+B filtrate returns to D02R's wash inlet, the fresh wash B buying only "
    "the B. W02H's A+B and W02R's H+rest leave the plant.",
    "A recycle stays at its filter's temperature; Feed C's B is untouched. "
    "Filtrate 2 is not recycled yet (TODO).",
]

# Per-unit solids model: unit -> (kind, [short lines]).
PB_UNITS = {
    "CR01H": ("pb", ["F crystallizes"]),
    "CR02H": ("pb", ["F crystallizes"]),
    "D02H": ("pb", ["F: all kinetics (wash in H)"]),
    "D01H": ("pb", ["F dissolves"]),
    "CR02R": ("pb", ["F dissolves; D, E, J crystallize"]),
    "D01R": ("pb", ["D, E, J crystallize"]),
    "D02R": ("pass", ["D, E carried unchanged", "zero kinetics"]),
    "D03R": ("pb", ["D, E dissolve in L"]),
}

LITE_UNITS = {
    "CR01H": ("mass", ["F crystallizes"]),
    "CR02H": ("mass", ["F crystallizes"]),
    "D02H": ("mass", ["F dissolves"]),
    "D01H": ("mass", ["F dissolves"]),
    "CR02R": ("mass", ["F dissolves; D, E, J crystallize"]),
    "D01R": ("mass", ["D, E, J both ways"]),
    "D02R": ("mass", ["no transfer: passes solids on"]),
    "D03R": ("mass", ["D, E dissolve (Apelblat)"]),
}

FULL_PB_SCRIPTS = [
    # (script, coupling, solver, run time for 16 h, states)
    ("full/Coupled/Flowsheet.py", "Coupled", "CVode, GMRES", "~60 min", 1024),
    ("full/Coupled/Flowsheet_dae.py", "Coupled", "IDA", "194 min", 1024),
    ("full/Coupled/Flowsheet_alg.py", "Coupled", "IDA, links algebraic",
     "729 min", 1822),
    ("full/Sequential/Flowsheet.py", "Sequential", "CVode per unit",
     "36.8 min", 1024),
]

MODELS = {
    "full": {
        "title": "full: population balances",
        "tier": "full",
        "summary": "Every vessel with its own finite-volume population balances.",
        "streams": "full/Coupled/results/flowsheet_map_cache.json",
        "source": "full/Coupled/Flowsheet.py (CVode)",
        "out": "full/Coupled/results",
        "scripts": FULL_PB_SCRIPTS,
        "units": PB_UNITS,
        "cr02r_link": "D01H's F crystals into CR02R's F population,\n"
                      "where they dissolve and react",
        "recycle": False,
        "changes": [LINK_DISSOLVES, D02R_PASSES],
    },
    "full_direct": {
        "title": "full: DirectTransfer for fed crystals",
        "tier": "full",
        "summary": "Fed crystals turn into liquid by DirectTransfer; no "
                   "dissolution kinetics anywhere.",
        "streams": "full/Coupled/results_direct/flowsheet_simplified_streams.json",
        "source": "full/Coupled/Flowsheet_direct.py (CVode)",
        "out": "full/Coupled/results_direct",
        "scripts": [
            ("full/Coupled/Flowsheet_direct.py", "Coupled", "CVode, GMRES",
             "~27 min", 965),
            ("full/Sequential/Flowsheet_direct.py", "Sequential",
             "CVode per unit", "8.1 min", 953),
        ],
        "units": {
            "CR01H": ("pb", ["F crystallizes"]),
            "CR02H": ("pb_dt", ["fed F -> liquid, 1st order 0.1/s",
                                "own nucleation + growth"]),
            "D02H": ("pb_dt", ["fed F -> liquid, 1st order 0.1/s",
                               "own nucleation + growth"]),
            "D01H": ("pb_dt", ["fed F -> liquid, 1st order 0.1/s",
                               "own nucleation + growth"]),
            "CR02R": ("pb_dt", ["fed F -> liquid (F solid dropped)",
                                "D, E, J crystallize"]),
            "D01R": ("pb_dt", ["fed D, E -> liquid (J dropped)",
                               "D, E crystallize again"]),
            "D02R": ("pass", ["F01R cake into its own D, E PB",
                              "zero kinetics (stiff otherwise)"]),
            "D03R": ("pb_dt", ["fed D, E -> liquid",
                               "own nucleation + growth"]),
        },
        "cr02r_link": "D01H's F crystals onto CR02R's feed solid,\n"
                      "turned into liquid by DirectTransfer",
        "recycle": False,
        "changes": [
            "Every solid fed to CR02H, D02H, D01H, CR02R, D01R and D03R goes "
            "onto an extra feed-solid phase that DirectTransfer.first_order"
            "(0.1 /s) turns into liquid. Dissolution rates are zero; each "
            "vessel keeps its own nucleation and growth, so anything beyond "
            "saturation crystallizes again.",
            "CR02R's F and D01R's J solids are gone (they only ever dissolved).",
            "Exception: D02R takes the F01R cake's crystals straight into its "
            "own D and E population balances with zero kinetics; D01R's "
            "kinetics there made it extremely stiff for a ~0.001 % change.",
        ],
    },
    "full_mom": {
        "title": "full: method of moments",
        "tier": "full",
        "summary": "Population balances as moments mu0..mu3 instead of "
                   "finite volumes.",
        "streams": "full/Coupled/results_mom/flowsheet_mom_streams.json",
        "source": "full/Coupled/Flowsheet_mom.py (CVode)",
        "out": "full/Coupled/results_mom",
        "scripts": [
            ("full/Coupled/Flowsheet_mom.py", "Coupled", "CVode", "8.5 min", 159),
            ("full/Coupled/Flowsheet_mom_dae.py", "Coupled", "IDA",
             "21.0 min", 159),
            ("full/Coupled/Flowsheet_mom_alg.py", "Coupled",
             "IDA, links algebraic", "19.4 min", 303),
        ],
        "units": {name: ("pass" if kind == "pass" else "mom", lines)
                  for name, (kind, lines) in PB_UNITS.items()},
        "cr02r_link": "D01H's F crystals into CR02R's F moments,\n"
                      "where they dissolve and react",
        "recycle": False,
        "changes": [
            "Every population balance is carried as moments mu0..mu3. Exact "
            "for nucleation and growth, since every unit's growth is size "
            "independent.",
            "Dissolution uses a self-similar closure: every moment shrinks at "
            "the same relative rate (3 D mu2/mu3), which removes the FVM's "
            "dissolved mass but keeps mean sizes fixed while dissolving.",
            "No filter check against ContinuousFilter (it needs a resolved "
            "size distribution).",
            LINK_DISSOLVES, D02R_PASSES,
        ],
    },
    "full_recycle": {
        "title": "full + recycle streams",
        "tier": "full",
        "summary": "The full model with all of Filtrate 1 recycled to CR01H, "
                   "W02H's H+rest and W02R's A+B filtrate back to "
                   "their own wash inlet.",
        "streams": "full/Coupled/results_recycle/flowsheet_streams.json",
        "source": "full/Coupled/Flowsheet_recycle.py (CVode)",
        "out": "full/Coupled/results_recycle",
        "scripts": [
            # 570 min / 1025 states is what results_recycle/run_full.log
            # -- the folder this entry names as its output -- actually
            # reports, with 3 tears. The 203 min / 1024 states / 1 tear
            # quoted here before is results_recycle_D01R20C, a different
            # configuration.
            ("full/Coupled/Flowsheet_recycle.py", "Coupled",
             "CVode, tear iterated", "570 min", 1025),
            ("full/Coupled/Flowsheet_recycle_dae.py", "Coupled",
             "IDA, tear iterated", "437 min", 1024),
            ("full/Coupled/Flowsheet_recycle_dae.py --tear algebraic",
             "Coupled", "IDA, tear algebraic", "264 min", 1037),
        ],
        "units": PB_UNITS,
        "cr02r_link": "D01H's F crystals into CR02R's F population,\n"
                      "where they dissolve and react",
        "recycle": True,
        "changes": RECYCLE_ASSUMPTIONS + [LINK_DISSOLVES, D02R_PASSES],
    },
    "med": {
        "title": "med: crystals form only in the crystallizers",
        "tier": "med",
        "summary": "Nucleation and growth only in CR01H, CR02H, CR02R and "
                   "D01R; DirectTransfer dissolves J in D01R and D, E in D03R.",
        "streams": "med/Sequential/results/flowsheet_medium_streams.json",
        "source": "med/Sequential/Flowsheet.py",
        "out": "med/Sequential/results",
        "scripts": [
            ("med/Sequential/Flowsheet.py", "Sequential", "CVode per unit",
             "15.1 min", 1006),
        ],
        "units": {
            "CR01H": ("pb", ["F crystallizes"]),
            "CR02H": ("pb", ["F crystallizes"]),
            "D02H": ("pb", ["F dissolves only", "nucleation, growth = 0"]),
            "D01H": ("pb", ["F dissolves only", "nucleation, growth = 0"]),
            "CR02R": ("pb", ["F dissolves; D, E, J crystallize"]),
            "D01R": ("pb_dt", ["D, E: full PB kinetics",
                               "J: DirectTransfer to J_SOLUBILITY"]),
            "D02R": ("pass", ["D, E carried unchanged", "zero kinetics"]),
            "D03R": ("dt", ["D, E: DirectTransfer to Apelblat",
                            "nucleation, growth = 0"]),
        },
        "cr02r_link": "D01H's F crystals into CR02R's F population,\n"
                      "where they dissolve and react",
        "recycle": False,
        "changes": [
            "Crystallization happens only in the crystallizers (CR01H, CR02H, "
            "CR02R, D01R): nucleation and growth are zero in D02H, D01H, D02R "
            "and D03R. D02H and D01H keep their PB dissolution of F.",
            "D01R dissolves J, and D03R dissolves D and E, by DirectTransfer "
            "from a feed solid: rate = k m_solid (1 - S/S_sat), clipped, with "
            "k = 0.1 /s and each unit's own solubility law (--law linear: "
            "zero order). A feed solid never leaves its vessel.",
            "CR02R's few F crystals still dissolve inside the CR02R -> D01R "
            "link (D01R has no solubility law for F).",
        ],
    },
    "lite": {
        "title": "lite: one mass-based solid per vessel",
        "tier": "lite",
        "summary": "No size distributions: every vessel holds one solid "
                   "phase of species masses, exchanged with the liquid by "
                   "DirectTransfer.",
        "streams": "lite/Coupled/results/flowsheet_lite_concurrent_streams.json",
        "source": "lite/Coupled/Flowsheet.py",
        "out": "lite/Coupled/results",
        "scripts": [
            ("lite/Sequential/Flowsheet.py", "Sequential", "CVode per unit",
             "1.1 min", 195),
            ("lite/Coupled/Flowsheet.py", "Coupled", "CVode", "1.4 min", 195),
        ],
        "units": LITE_UNITS,
        "cr02r_link": "D01H's solid joins CR02R's mass solid,\n"
                      "where F dissolves and reacts",
        "recycle": False,
        "changes": [
            "Each vessel is built by its own script (medium settings), its "
            "population balances are read for their solubility laws and "
            "removed, and ONE solid phase holding every species as a mass "
            "takes their place. It leaves with the outlet like crystals did.",
            "One two-way DirectTransfer per species with a solubility law: "
            "dissolves k m_solid (1 - S/S_sat), crystallizes k m_liquid "
            "(1 - S_sat/S), clipped; k = 0.1 /s (--law linear: zero order).",
            "Filters split the solid with their own solids loss and cake "
            "liquid. lite/Coupled smooths the clip at saturation (softplus, "
            "KINK_WIDTH 1e-3): the hard kink took 25.6 h for 16 h.",
        ],
    },
    "lite_recycle": {
        "title": "lite + recycle streams",
        "tier": "lite",
        "summary": "The lite model with all of Filtrate 1 recycled to CR01H, "
                   "W02H's H+rest and W02R's A+B filtrate back to "
                   "their own wash inlet.",
        "streams": "lite/Coupled/results_recycle/flowsheet_streams.json",
        "source": "lite/Coupled/Flowsheet_recycle.py (CVode)",
        "out": "lite/Coupled/results_recycle",
        "scripts": [
            ("lite/Coupled/Flowsheet_recycle.py", "Coupled",
             "CVode, tear iterated", "2.8 min", 195),
            ("lite/Coupled/Flowsheet_recycle_dae.py", "Coupled",
             "IDA, tear algebraic", "6.5 min", 208),
        ],
        "units": LITE_UNITS,
        "cr02r_link": "D01H's solid joins CR02R's mass solid,\n"
                      "where F dissolves and reacts",
        "recycle": True,
        "changes": RECYCLE_ASSUMPTIONS + [
            "Lite model: one mass-based solid per vessel, two-way "
            "DirectTransfer limited by each unit's solubility law.",
        ],
    },
}
