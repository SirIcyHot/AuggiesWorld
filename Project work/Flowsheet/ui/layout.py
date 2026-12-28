"""The plant layout the Flowsheet tab draws.

The same arrangement the repository's own maps use
(``flowsheet_visual.draw_map``): two rows of five columns, the H side along
the top and the R side along the bottom, with ``D01H -> CR02R`` wrapping
from the end of one row to the start of the next.

    CR01H -> CR02H -> [F01H] -> W02H -> D01H
                                          |
      +-----------------------------------+
      |
      +-> CR02R -> D01R -> [F01R] -> W02R -> D03R -> product

A block is not always one unit op. The filters are steady-state splits
evaluated inside a link, not vessels, so they are drawn as link steps; each
wash block is a dissolver vessel plus a filter link (W02H = D02H + F02H,
W02R = D02R + F02R) and is drawn as one block, exactly as the maps do.

This is plain data -- no PharmaPy, no flowsheet import -- so the server can
answer ``/api/flowsheet`` before any run exists. The flows that fill it in
come from whichever run the page is showing.
"""

from __future__ import annotations

BLOCKS = (
    {"id": "CR01H", "row": 0, "column": 0, "kind": "vessel",
     "title": "CR01H", "subtitle": "reactive crystallizer",
     "units": ["CR01H"], "feeds": ["Feed A", "Feed C"],
     "outlet": "CR01H out"},
    {"id": "CR02H", "row": 0, "column": 1, "kind": "vessel",
     "title": "CR02H", "subtitle": "reactive crystallizer",
     "units": ["CR02H"], "feeds": ["A push"], "outlet": "CR02H out"},
    {"id": "F01H", "row": 0, "column": 2, "kind": "filter",
     "title": "F01H", "subtitle": "filter (link step)",
     "units": [], "feeds": [], "outlet": "F01H cake",
     "waste": "Filtrate 1",
     "note": "A steady-state split inside the link, with "
             "ContinuousFilter's settings and no holdup."},
    {"id": "W02H", "row": 0, "column": 3, "kind": "wash",
     "title": "W02H", "subtitle": "reslurry wash in H (D02H + F02H)",
     "units": ["D02H", "F02H"], "feeds": ["W02H wash H"],
     "outlet": "W02H cake", "waste": "W02H filtrate",
     "note": "Two unit ops reported as one block: the D02H wash dissolver "
             "and the F02H filter."},
    {"id": "D01H", "row": 0, "column": 4, "kind": "vessel",
     "title": "D01H", "subtitle": "dissolver (H)",
     "units": ["D01H"], "feeds": ["Feed H"], "outlet": "D01H out"},
    {"id": "CR02R", "row": 1, "column": 0, "kind": "vessel",
     "title": "CR02R", "subtitle": "reactive crystallizer",
     "units": ["CR02R"], "feeds": ["CR02R makeup"], "outlet": "CR02R out"},
    {"id": "D01R", "row": 1, "column": 1, "kind": "vessel",
     "title": "D01R", "subtitle": "antisolvent crystallizer",
     "units": ["D01R"], "feeds": ["Feed B"], "outlet": "D01R out"},
    {"id": "F01R", "row": 1, "column": 2, "kind": "filter",
     "title": "F01R", "subtitle": "filter (link step)",
     "units": [], "feeds": [], "outlet": "F01R cake",
     "waste": "Filtrate 2",
     "note": "A steady-state split inside the link, with "
             "ContinuousFilter's settings and no holdup."},
    {"id": "W02R", "row": 1, "column": 3, "kind": "wash",
     "title": "W02R", "subtitle": "reslurry wash in B (D02R + F02R)",
     "units": ["D02R", "F02R"], "feeds": ["W02R wash B"],
     "outlet": "W02R cake", "waste": "W02R filtrate",
     "note": "Two unit ops reported as one block: the D02R wash dissolver "
             "and the F02R filter."},
    {"id": "D03R", "row": 1, "column": 4, "kind": "vessel",
     "title": "D03R", "subtitle": "dissolver (L) -- product",
     "units": ["D03R"], "feeds": ["Feed L"], "outlet": "D03R product",
     "product": True},
)

#: Block to block, in process order. ``wrap`` is the one that leaves the end
#: of the top row for the start of the bottom one.
EDGES = (
    {"from": "CR01H", "to": "CR02H", "stream": "CR01H out"},
    {"from": "CR02H", "to": "F01H", "stream": "CR02H out"},
    {"from": "F01H", "to": "W02H", "stream": "F01H cake"},
    {"from": "W02H", "to": "D01H", "stream": "W02H cake"},
    {"from": "D01H", "to": "CR02R", "stream": "D01H out", "wrap": True},
    {"from": "CR02R", "to": "D01R", "stream": "CR02R out"},
    {"from": "D01R", "to": "F01R", "stream": "D01R out"},
    {"from": "F01R", "to": "W02R", "stream": "F01R cake"},
    {"from": "W02R", "to": "D03R", "stream": "W02R cake"},
)

#: Which unit op each wash block's holdup is reported on, since the wash
#: dissolvers discharge straight into their filter inside the block.
WASH_BLOCKS = {"W02H": ("D02H", "F02H"), "W02R": ("D02R", "F02R")}

#: Streams that enter or leave the plant, for the balance panel.
PLANT_IN = ("Feed A", "Feed C", "A push", "W02H wash H", "Feed H",
            "CR02R makeup", "Feed B", "W02R wash B", "Feed L")
PLANT_OUT = ("Filtrate 1", "W02H filtrate", "Filtrate 2", "W02R filtrate",
             "D03R product")


def plant() -> dict:
    return {
        "blocks": [dict(block) for block in BLOCKS],
        "edges": [dict(edge) for edge in EDGES],
        "wash_blocks": {k: list(v) for k, v in WASH_BLOCKS.items()},
        "plant_in": list(PLANT_IN),
        "plant_out": list(PLANT_OUT),
        "rows": 2,
        "columns": 5,
    }


#: The filters. Each is a steady-state split evaluated inside a link
#: rather than a vessel with state, which is why they are drawn dashed and
#: why they have no entry in ``cv.members``. They still have settings that
#: reach the solver -- solids loss, cake moisture -- so the Unit ops grid
#: carries them. F02H and F02R take F01H's and F01R's settings, which the
#: prover reports as an alias rather than leaving you to find out.
LINK_UNITS = ("F01H", "F02H", "F01R", "F02R")
