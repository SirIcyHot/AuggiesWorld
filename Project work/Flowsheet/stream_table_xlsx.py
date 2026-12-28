"""Write a results folder's stream table as an Excel workbook.

The same table as ``flowsheet_visual.draw_table`` (the
``flowsheet_stream_table.png`` figure), from the same
``flowsheet_streams.json``, with every flow as a real number in g/s instead
of a 3-significant-figure label, and the liquid/solid shading kept.

    python stream_table_xlsx.py full/Coupled/results_recycle
    python stream_table_xlsx.py <folder> --out <file.xlsx>
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent          # Project work/Flowsheet
sys.path.insert(0, str(HERE))
from stream_volume import is_cake, record_volume  # noqa: E402

from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

LIQUID_COLOR = (0x2A, 0x78, 0xD6)   # flowsheet_visual.LIQUID_COLOR
SOLID_COLOR = (0xEB, 0x68, 0x34)    # flowsheet_visual.SOLID_COLOR
GRID_COLOR = "E5E4E0"
HEADER_FILL = "F0EFEC"
FONT = "Arial"
FIXED = ["Stream", "Phase", "T [K]", "Total [g/s]", "L/s", "Holdup [L]"]


def phase_totals(record):
    return sum(record["liquid"].values()), sum(record["solid"].values())


def phase_label(record):
    liquid, solid = phase_totals(record)
    if solid <= 0:
        return "liquid"
    if liquid <= 0:
        return "solid"
    return "wet cake" if solid > liquid else "slurry"


def shade(color, value):
    """flowsheet_visual.draw_table's tint: 0.001 g/s faint, 10 g/s strongest."""
    import math
    level = min(max((math.log10(value * 1e3) + 3.0) / 4.0, 0.0), 1.0)
    amount = 0.08 + 0.55 * level
    return "".join(f"{round(amount * c + (1 - amount) * 255):02X}"
                   for c in color)


def build(folder: Path, out: Path, title: str) -> Path:
    raw = json.loads((folder / "flowsheet_streams.json").read_text())
    streams = raw["streams"]
    liquids = sorted({n for s in streams.values() for n in s["liquid"]})
    solids = sorted({n for s in streams.values() for n in s["solid"]})
    columns = FIXED + [f"{n} (l)" for n in liquids] + [f"{n} (s)" for n in solids]
    first_species = len(FIXED) + 1          # 1-based column of "<first> (l)"
    last_species = len(columns)

    wb = Workbook()
    ws = wb.active
    ws.title = "Stream table"
    edge = Side(style="thin", color=GRID_COLOR)
    border = Border(left=edge, right=edge, top=edge, bottom=edge)

    ws.append(columns)
    for cell in ws[1]:
        cell.font = Font(name=FONT, size=10, bold=True)
        cell.fill = PatternFill("solid", fgColor=HEADER_FILL)
        cell.border = border
        cell.alignment = Alignment(horizontal="right", wrap_text=True)
    ws["A1"].alignment = Alignment(horizontal="left", wrap_text=True)
    ws["B1"].alignment = Alignment(horizontal="left", wrap_text=True)

    for label, record in streams.items():
        row = ws.max_row + 1
        span = (f"{get_column_letter(first_species)}{row}:"
                f"{get_column_letter(last_species)}{row}")
        ws.cell(row, 1, label)
        ws.cell(row, 2, phase_label(record))
        ws.cell(row, 3, round(float(record["temp"]), 2))
        ws.cell(row, 4, f"=SUM({span})")      # g/s, the species columns
        if not is_cake(label):
            ws.cell(row, 5, record_volume(record))
        if "holdup_L" in record:
            ws.cell(row, 6, float(record["holdup_L"]))
        for offset, (name, phase) in enumerate(
                [(n, "liquid") for n in liquids] + [(n, "solid") for n in solids]):
            value = float(record[phase].get(name, 0.0))
            if value <= 0:
                continue
            cell = ws.cell(row, first_species + offset, value * 1e3)
            cell.fill = PatternFill("solid", fgColor=shade(
                LIQUID_COLOR if phase == "liquid" else SOLID_COLOR, value))

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        for cell in row:
            cell.font = Font(name=FONT, size=10)
            cell.border = border
            if cell.column == 3:
                cell.number_format = "0.00"
            elif cell.column >= 4:
                cell.number_format = "0.0000E+00" if cell.column >= first_species \
                    else "0.0000"
        row[0].alignment = Alignment(horizontal="left")
        row[1].alignment = Alignment(horizontal="left")

    ws.freeze_panes = ws.cell(2, first_species)
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 10
    for index in range(3, last_species + 1):
        ws.column_dimensions[get_column_letter(index)].width = 11

    notes = wb.create_sheet("Notes")
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")
    for line in [
        (f"{title}: stream table"),
        "",
        "Flows in g/s at the final time of the run (steady state).",
        "L/s is at the steady-state density; a wet cake is not pumped, so it "
        "has none. Holdup [L] is the vessel's contents on the row its "
        "discharge appears (stream_volume.HOLDUP_ROWS).",
        "'(l)' is dissolved, '(s)' is crystals. Cell shading matches the "
        "figure: blue dissolved, orange crystals, darker means more flow.",
        "Total [g/s] is =SUM of that row's species columns.",
        "",
        f"Source: {(folder / 'flowsheet_streams.json')}",
        f"Same data as: {(folder / 'flowsheet_stream_table.png')}",
        f"Solver wall time [s]: {raw.get('wall_s', '')}",
        f"Written by Flowsheet/stream_table_xlsx.py on {stamp}",
    ]:
        notes.append([line])
    for row in notes.iter_rows():
        row[0].font = Font(name=FONT, size=10,
                           bold=row[0].row == 1)
        row[0].alignment = Alignment(wrap_text=True, vertical="top")
    notes.column_dimensions["A"].width = 110

    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder", help="results folder, relative to Flowsheet/")
    p.add_argument("--out", default=None)
    p.add_argument("--title", default=None)
    args = p.parse_args()
    folder = Path(args.folder)
    if not folder.is_absolute():
        folder = HERE / folder
    out = Path(args.out) if args.out else folder / "flowsheet_stream_table.xlsx"
    title = args.title or folder.parents[1].name + " + " + folder.name
    path = build(folder, out, title)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
