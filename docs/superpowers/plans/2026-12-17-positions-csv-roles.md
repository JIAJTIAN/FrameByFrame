# Positions CSV → Sample Roles Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the Visual Rack Builder (and a Task Builder button) fill sample roles from the sample-stage app's positions CSV.

**Architecture:** A Qt-free parser turns the CSV into the rack builder's per-group position dicts plus warnings. The rack builder gets a File-menu action that loads it; the Task Builder gets a button that opens the rack builder already loaded. OK in the rack builder applies, through the existing `result_payload()` path.

**Tech Stack:** Python 3.10, stdlib `csv`, PySide6 via `aswaxs_live.app.qt`, pytest (pydm-env).

**Spec:** `docs/superpowers/specs/2026-12-17-positions-csv-roles-design.md`

## Global Constraints

- Rows whose role is Skip/Inlet/Outlet/Channel/Observation/Interpolated get no group. The other rows are numbered 1…N in CSV order, and N becomes the group count. The role comes from the CSV `role` column, with no guessing from names.
- The CSV is only read. No change to the sample-stage app, the plan, or the reduction.
- Run on `main` only; keep existing uncommitted work; version 6.22.0 in `src/aswaxs_live/__init__.py`.
- Interpreter: `C:\Users\jiajtian\AppData\Local\anaconda3\envs\pydm-env\python.exe`; tests `-m pytest -q -p no:warnings tests`; Qt tests use `QT_QPA_PLATFORM=offscreen`.
- Commit when done; do not push.

## Review Focus

1. A file saved by the app's own Save (headers `x,y,z` with axis names such as `s_x`) and a Bluesky export (`s_x,s_y,s_z,name,…`): both must load the same way → test in Task 1.
2. A CSV with a BOM (Excel / the Yb file) must still find the `name` column → test in Task 1.
3. Two rows that share a name used as a solvent reference: take the first match and warn → test in Task 1.
4. A Reducer Pairs export loaded on top of a rack that already has GC/Air/Empty must keep them → test in Task 1.
5. Cancelling the file dialog must leave the rack and the Task Builder unchanged → test in Task 2.

---

### Task 1: CSV parser

**Files:**
- Create: `src/aswaxs_live/tools/rack_builder/positions_csv.py`
- Test: `tests/test_positions_csv.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass
  class PositionsImport:
      positions: list[dict[str, object]]   # one per group: {"role": str, "name": str, "solvent_group": int}
      warnings: list[str]
      rows_read: int                       # CSV data rows
      group_rows: list[int]                # CSV row number (1-based) of each group, in group order
  def read_positions_csv(path: str | Path,
                         existing: list[dict[str, object]] | None = None) -> PositionsImport
  ```
  `len(positions)` is the new group count: CSV rows minus the left-out roles. For the
  Reducer Pairs format it is `max(len(existing or []), largest sample/solvent group)`.
  ```python
  NOT_MEASURED_ROLES = {"skip", "inlet", "outlet", "channel", "observation", "interpolated"}
  ```
  Roles are the rack builder's strings: `"Sample" "Solvent" "GC" "Air" "Empty" "Skip"` (import them from `aswaxs_live.tools.rack_builder.app` only if that does not pull Qt; otherwise define the same constants in `positions_csv.py` and have `app.py` import them from there).

- [ ] **Step 1: Write the failing tests** (write CSVs to `tmp_path`)
  - `test_rows_become_groups_in_order`: Bluesky header `name,s_x,s_y,s_z,role,layout,group,solvent_group,note`. Rows: GC/GC, Air/Air, Hexane/Solvent, s1/Sample with solvent `Hexane`, Empty Capillary/Empty. Result: roles `["GC","Air","Solvent","Sample","Empty"]`, names match, `positions[3]["solvent_group"] == 3`, `warnings == []`, `group_rows == [1,2,3,4,5]`.
  - `test_left_out_rows_renumber_groups`: rows Screen/Skip, GC/GC, Inlet-1/Inlet, Hexane/Solvent, s1/Sample with solvent `Hexane`, Obs/Observation, s2/Sample with solvent `4` (CSV row 4 = Hexane). Result: 4 groups `["GC","Solvent","Sample","Sample"]`, `group_rows == [2,4,5,7]`, both samples have `solvent_group == 2`, `rows_read == 7`.
  - `test_comment_lines_are_ignored`: a `# made with sample stage` first line, a `#name,s_x,s_y,s_z,role,layout,group,solvent_group,note` header, a commented-out position row `#PTFE,-44.5,11.4,23.4,Sample,…` between GC and s1 → PTFE is not read, s1 is group 3, and a solvent row-number reference counts data rows only.
  - `test_uncommented_non_measured_role_warns`: a data row with role `Inlet` gets no group and a warning containing `"comment it out"`.
  - `test_solvent_number_matches_group_column_first`: Hexane's `group` column is `S1`; s1's `solvent_group` is `S1` → Hexane's new group. A numeric `group` value `9` on Hexane with s1 `solvent_group` `9` → Hexane, not CSV row 9.
  - `test_reference_to_left_out_row_warns`: s1 `solvent_group` `Screen` (a Skip row) → `0` plus a warning containing `"Screen"`.
  - `test_blank_role_is_sample_standard_is_skip_group`: blank role → `"Sample"`; `Standard`, `Background` get a group with role `"Skip"`; one warning containing `"2"`.
  - `test_unknown_solvent_reference_warns`: `solvent_group` `foo` → `0` plus a warning containing `"foo"`.
  - `test_duplicate_solvent_name_takes_first`: two rows named `Water` (groups 2 and 4); s1 → `2`, plus a warning.
  - `test_app_save_format_and_bom`: header `name,s_x,s_y,s_z,role,…` written with `encoding="utf-8-sig"`; also a header using `x,y,z`. Both parse to the same roles.
  - `test_reducer_pairs_format`: header `name,sample_group,solvent_group,sample_x,sample_y,sample_z,role`, rows `10pEr,6,4` and `5pEr,7,4`; `existing` has GC at 1, Air at 2, Empty at 3; `group_count=9` → group 6 `{"Sample","10pEr",4}`, group 7 likewise, groups 1–3 kept, group 4 becomes `"Solvent"` named `"solvent"` if it was Skip.
  - `test_missing_role_column_rejected`: a CSV with only `s_x,s_y` raises `ValueError` whose message mentions `role`.

- [ ] **Step 2: Run, expect failure** (`ModuleNotFoundError`)
  Run: `QT_QPA_PLATFORM=offscreen <pydm-env python> -m pytest -q -p no:warnings tests/test_positions_csv.py`

- [ ] **Step 3: Implement `read_positions_csv`**
  - Open with `encoding="utf-8-sig"`; drop `#` lines (taking a `#` line as the header only when no header has been found and it names x/y columns), then use `csv.DictReader` on the rest.
  - Header keys are canonicalised as lower case with spaces/dashes → `_`.
  - Reducer Pairs format = the header has `sample_group`.
  - Role match is case-insensitive.
  - Name references are matched against stripped, case-folded names.

- [ ] **Step 4: Run, expect pass** (same command)

- [ ] **Step 5: Commit** `git add -- src/aswaxs_live/tools/rack_builder/positions_csv.py tests/test_positions_csv.py && git commit -m "Positions CSV parser for sample roles" -- <same paths>`

### Task 2: Rack builder and Task Builder wiring, version, README

**Files:**
- Modify: `src/aswaxs_live/tools/rack_builder/app.py`
- Modify: `src/aswaxs_live/app/dashboard.py` (`open_rack_builder` ~line 2960; pair buttons ~line 2334)
- Modify: `src/aswaxs_live/__init__.py` (6.19.0), `README.md` (one short item next to the Visual Rack Builder text)
- Test: `tests/test_positions_csv_dialog.py`

**Interfaces:**
- Consumes: `read_positions_csv`, `PositionsImport` (Task 1).
- Produces:
  - `RackBuilderDialog.load_positions_csv(path: str | Path) -> list[str]`: replaces `self.positions` (the rack resizes to the new group count through `set_group_count`), refreshes the table and canvas, and returns the warnings. It does not show dialogs. When the count changes, the first message is `"{n} groups from {rows} rows; group count {old} → {n}"`.
  - `RackResult` gains `group_count: int` (always `len(self.positions)`). `MainWindow.open_rack_builder` sets `group_spin` to it when it differs and logs the change.
  - `RackBuilderDialog.choose_positions_csv() -> None`: the File-menu action "Load Positions CSV…". It opens a file dialog (filter `CSV files (*.csv)`); on cancel it does nothing. It then calls `load_positions_csv` and shows the warnings in one `QMessageBox.warning` if there are any.
  - `MainWindow.open_rack_builder(csv_path: str | None = None) -> None`: when `csv_path` is given, calls `dialog.load_positions_csv(csv_path)` before `exec()`, and shows its warnings after the dialog opens (`QTimer.singleShot(0, …)`).
  - Task Builder button "Load Positions CSV…" placed after "Visual Rack Builder". It asks for the file (start folder: the parent of the builder's raw folder, if set); on cancel it does nothing; otherwise `open_rack_builder(path)`.

- [ ] **Step 1: Write the failing offscreen tests**
  - `test_dialog_loads_csv`: build `RackBuilderDialog(group_count=13)`, then `load_positions_csv(csv)` (the 5-row CSV from Task 1). `result_payload()` gives `group_count == 5`, `gc_group == 1`, `air_group == 2`, `empty_group == 5`, `pairs == [("s1", 4, 3)]`; the returned warnings start with `"5 groups from 5 rows; group count 13 → 5"`.
  - `test_dashboard_opens_rack_with_csv`: monkeypatch `RackBuilderDialog.exec` to return `Accepted`, call `window.open_rack_builder(csv)`, then check that `group_spin`, the GC/Air/Empty spins and the pair table hold the CSV values. Follow the existing dashboard test setup (see `tests/test_task_output_folder.py` for how the window is built, including the `DEFAULT_QUEUE_PATH` patch).
  - `test_cancel_file_dialog_changes_nothing`: monkeypatch `QFileDialog.getOpenFileName` to return `("", "")`. After the button handler runs, the pair table and spins are unchanged and no rack dialog opened.

- [ ] **Step 2: Run, expect failure**
  Run: `QT_QPA_PLATFORM=offscreen <pydm-env python> -m pytest -q -p no:warnings tests/test_positions_csv_dialog.py`

- [ ] **Step 3: Implement** the interfaces above, bump the version to `6.22.0`, and add a README item: "Positions CSV (6.22.0): Load Positions CSV… fills the rack from the sample-stage CSV: row n = group n, roles from the role column."

- [ ] **Step 4: Run the new tests, then the full suite**
  Expected: all pass (401 + new).

- [ ] **Step 5: Real-data probe (read only)**
  - Copy `Y:\ASWAXS\uchicago_paul_alivisatos\ESAF-300944_2026-06-09\Yuxuan\aswaxs_positions.csv` to the scratchpad and fill its role column there (Air→Air, GC→GC, PTFE→Standard, s1–s10→Sample with solvent `Hexane`, Hexane→Solvent, Empty Capillary→Empty).
  - Load it in an offscreen dashboard set to 13 groups and take a screenshot of the rack.
  - Confirm group count 15, `gc=2, air=1, empty=15`, and ten pairs `(s1..s10, 4..13, 14)`.
  - Then mark PTFE as Skip in the copy: group count 14, samples at 3–12, Hexane 13, empty 14.
  - Load the unedited original: all 15 rows come in as Sample, and nothing crashes.

- [ ] **Step 6: Commit** the modified files by path: `6.22.0: Load Positions CSV fills sample roles from the sample-stage CSV`.
