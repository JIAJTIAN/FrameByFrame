"""Read the sample-stage positions CSV and match it to a plan's logged coordinates (Qt-free).

File layout (sample-stage app, ASWAXS_Collector): ``name, s_x, s_y, s_z, role, layout, group,
solvent_group, note``. Lines starting with ``#`` are comments, including the rows the app saved
as skipped (one cell ``# Skip: name=... | s_x=...``). Before a header has been found, a ``#``
line naming the x and y columns is the header (the app's own reader does the same). Row
numbers count uncommented data rows only. The file is only read.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

# Two positions are the same spot when every logged motor agrees within this (mm).
POSITION_TOLERANCE_MM = 0.001
ROLE_NAMES = {"sample": "Sample", "solvent": "Solvent", "gc": "GC", "air": "Air", "empty": "Empty"}
# A file saved without axis names has x/y/z columns; the stage motors are s_x/s_y/s_z.
AXIS_ALIASES = {"x": "s_x", "y": "s_y", "z": "s_z"}


@dataclass
class PositionRow:
    row: int  # 1-based, uncommented data rows only
    name: str
    role: str  # Sample/Solvent/GC/Air/Empty, or the CSV text for any other role (Skip, Inlet, ...)
    group_label: str
    solvent_ref: str
    values: dict[str, str] = field(default_factory=dict)

    def coordinate(self, column: str) -> float | None:
        text = str(self.values.get(column, "")).strip()
        try:
            return float(text) if text else None
        except ValueError:
            return None


@dataclass
class PositionsTable:
    path: Path
    columns: list[str]
    rows: list[PositionRow]


def _canonical(name: str) -> str:
    return str(name).strip().lstrip("#").strip().lower().replace(" ", "_").replace("-", "_")


def _is_header(cells: Sequence[str]) -> bool:
    names = {_canonical(cell) for cell in cells}
    return bool(names & {"x", "s_x"}) and bool(names & {"y", "s_y"})


def read_positions_csv(path: str | Path) -> PositionsTable:
    """Parse one positions CSV. ValueError when it has no position header or no role column."""
    path = Path(path)
    header: list[str] | None = None
    data: list[list[str]] = []
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as handle:
        for cells in csv.reader(handle):
            if not cells or not any(cell.strip() for cell in cells):
                continue
            if cells[0].strip().startswith("#"):
                if header is None and _is_header(cells):
                    header = [_canonical(cell) for cell in cells]
                continue
            if header is None:
                if _is_header(cells):
                    header = [_canonical(cell) for cell in cells]
                continue
            data.append(cells)
    if header is None:
        raise ValueError(f"{path.name}: no header with x/s_x and y/s_y columns")
    if not any(alias in header for alias in AXIS_ALIASES.values()):
        header = [AXIS_ALIASES.get(name, name) for name in header]
    if "role" not in header:
        raise ValueError(f"{path.name}: no role column")
    rows = []
    for number, cells in enumerate(data, start=1):
        values = {name: cells[index].strip() if index < len(cells) else "" for index, name in enumerate(header)}
        role_text = values.get("role", "").strip()
        role = ROLE_NAMES.get(role_text.lower(), role_text) if role_text else "Sample"
        rows.append(
            PositionRow(
                row=number,
                name=values.get("name", "").strip(),
                role=role,
                group_label=values.get("group", "").strip(),
                solvent_ref=values.get("solvent_group", "").strip(),
                values=values,
            )
        )
    return PositionsTable(path=path, columns=header, rows=rows)


def match_positions(
    table: PositionsTable, logged: Mapping[str, Sequence[object]]
) -> tuple[list[PositionRow] | None, str]:
    """The CSV row of each logged position, or (None, why not).

    Accepted only if every logged position matches exactly one data row on all logged motor
    columns the CSV has, within POSITION_TOLERANCE_MM. Logged lists that are no CSV column
    (a syringe rate) are not compared.
    """
    motors = [motor for motor in logged if motor in table.columns]
    if not motors:
        return None, f"{table.path.name}: none of the logged motors ({', '.join(logged)}) is a column"
    count = len(logged[motors[0]])
    matched: list[PositionRow] = []
    for index in range(count):
        try:
            wanted = {motor: float(logged[motor][index]) for motor in motors}  # type: ignore[arg-type]
        except (TypeError, ValueError, IndexError):
            return None, f"{table.path.name}: logged position {index + 1} is not a number"
        hits = [
            row for row in table.rows
            if all(
                (value := row.coordinate(motor)) is not None
                and abs(value - wanted[motor]) <= POSITION_TOLERANCE_MM + 1e-9
                for motor in motors
            )
        ]
        if len(hits) != 1:
            where = ", ".join(f"{motor}={wanted[motor]:g}" for motor in motors)
            found = "no row" if not hits else f"{len(hits)} rows"
            return None, f"{table.path.name}: position {index + 1} ({where}) matches {found}"
        matched.append(hits[0])
    return matched, ""
