# Finished online plan → Task Builder

## Intent

At the beamline the online 1-D reducer shows each plan as it is measured. When a
plan is done, the user should be able to right-click it and get a Task Builder
already filled for the offline ASAXS/SAXS reduction: raw folder, that scan's
files, energies × groups × frames, sample roles and pairs, and the calibration
that was just working online. The Task Builder today needs all of this typed or
picked by hand, and picking a folder that holds two scans (Er_ASWAXS_1 has
S_0023 and S_0024) already produced "selected 0 files, expects 4000".

## Decisions (user)

1. The sequence comes from the Bluesky plan's information plus the scan's file
   count: groups per energy from the plan, frames = files / (energies × groups).
2. The sample information goes into the Bluesky start document (`md`), not the
   areaDetector attribute file. No IOC changes.
3. The plan reads the sample-stage positions CSV itself (EasyBluesky sends only
   the motor columns). The CSV is always kept in the **raw data folder root**,
   i.e. `<experiment folder>/<sample_name>/`, next to `Pil300K/` and `Eig1M/`.
4. A typed `sample_list` text field stays as a fallback for scans without a CSV.
6. The CSV keeps only measurement positions; everything else is commented out (`#`).
   Uncommented rows are the groups, in order.
5. The start document reaches the online reducer through the ZMQ document
   stream it already subscribes to.

## Approaches considered

- Sample list typed per scan in the plan form: flexible, but retyped every scan.
- Hard-coded in `ASWAXS_Plans.py`: no typing, but a stale list labels the next
  user's run wrongly.
- EasyBluesky passes the CSV's extra columns: cleanest, but an EasyBluesky change
  (not ours to make).
- **Picked:** the plan reads the CSV from the raw folder root, checks it against
  the form's positions, and writes the list into `md`; typed list as fallback.

## Part A: plan file (`ASWAXS_Plans.py`)

Applies to `aswaxs_energy_scan` and `aswaxs_energy_scan_new`. Edited locally
(starting from the server copy the user confirms is current), checked with the
easy-bluesky-plans checker, uploaded by the user.

- New keyword parameters, before `md`:
  - `sample_csv: str = ""`: file name in the raw folder root (an absolute server
    path or a `Y:/…` path translated to the server data root is also accepted).
  - `sample_list: str = ""`: `name:role[:solvent]` entries separated by `;`, in
    position order.
- Raw folder root on the server = `os.path.join(_exp_dir_from_md(md), md["sample_name"])`,
  the folder `set_areadetector_hdf` already writes the detector folders into.
- Which source is used:
  1. `sample_list` not blank → the typed list.
  2. `sample_csv` given → that file; missing → refuse to start.
  3. Both blank → if the raw root holds exactly one `*.csv`, use it; none → no
     sample list (today's behaviour, one console line says so); several → no sample
     list, with a warning naming them (see below).
- CSV reading uses the same rules as FrameByFrame's positions-CSV import, including
  comment lines,
  (6.22.0 spec `2026-12-17-positions-csv-roles-design.md`): roles from the `role`
  column, case-insensitive; solvent by row name, `group` label or row number.
  The plan keeps its own small copy of the parser (the server cannot import
  FrameByFrame).
- **Position check (builder-check answer, my call: match by coordinates).** Each form
  position is matched to the CSV data row with the same coordinates (`s_x`, `s_y`, and
  any other CSV column named after a motor in the form) within 0.001 mm. Groups are
  numbered in the form's order. A form that uses part of a list (one of the
  sample-stage app's `_001.csv` chunks) still lines up; a solvent that is not in this
  scan becomes `solvent_group: None` with a console warning. A form position with no
  matching row, or matching two rows, is a mismatch. A typed `sample_list` is checked
  by count only.
- **Only an explicit choice stops a scan (my call).** A named `sample_csv` that is
  missing or mismatched, or a typed list of the wrong length, refuses to start. An
  automatically picked CSV that mismatches, or several CSVs in the raw root, never
  blocks the scan: it runs with `sample_source: "none"` and a loud console warning
  naming the reason.
- Keys added to `md` (all JSON-plain):
  - `samples`: list, one per measured position in order:
    `{"group": int, "csv_row": int | None, "name": str, "role": str,
    "solvent_group": int | None}`
  - `sample_source`: `"csv:<server path>"`, `"typed"` or `"none"`
  - `num_positions`, `num_frame`, `num_energies`, `energy_list_keV`
- The console prints the group → name/role table before the first move.

## Part B: FrameByFrame (version after 6.22.0)

- **Receiver** (`tools/online_reducer/zmq_receiver.py`): pass the whole start
  document on (new signal carrying detector, scan id, the document).
- **Engine**: keep the start document with the plan; write its relevant keys
  (`scan_id`, `plan_name`, `uid`, `time`, `sample_name`, `samples`,
  `sample_source`, `num_positions`, `num_frame`, `num_energies`,
  `energy_list_keV`, `exp_dir`, `remote_exp_dir`) into the plan's
  `frames_1d.h5` task record, so a plan reloaded from disk can still be sent.
- **Workspace**: right-click a plan row → **Send to Task Builder**. Enabled for a
  finished plan (stop document seen, or a plan loaded from disk) when the online
  reducer was opened from the dashboard; otherwise the item is absent.
- **Handoff contents** (the dashboard fills the Task Builder; nothing is queued
  until the user presses Add):
  - raw folder = the folder holding the detector folders of the plan's files
    (local path, after the reducer's server→local translation);
  - files per detector (my call; whether a beam-loss pause leaves extra files is
    unknown): the files the reducer recorded for this plan, in order, if their count is
    energies × groups × frames; else every `*_S_<scan>_*.h5` of this scan in that
    detector folder, sorted, if that count matches; else no files are filled and the
    message says which counts were found (never a silent shift of energies/groups);
  - energies = `len(energy_list_keV)`, else counted from the recorded energy steps;
    groups = `num_positions`; frames = `num_frame`;
  - roles: from `samples` (GC/Air/Empty = first group with that role; each Sample
    paired with its `solvent_group`, else the nearest Solvent as the rack builder
    does); if the start document has no samples and the raw root holds one CSV,
    open the Visual Rack Builder with it loaded (6.22.0 parser) and say it was not
    checked against this scan; never fill roles silently from an unchecked file;
  - PONI, mask and monitor per detector from the online setup;
  - task name `<sample_name>_S<scan, 4 digits>`, e.g. `Er_ASWAXS_1_S0023`;
    the 6.18.0 output-folder rule applies.
- Missing information (start document never seen, no samples) is listed in one
  message; whatever is known is still filled.

## Non-goals

- No areaDetector attribute file or IOC changes.
- No EasyBluesky changes.
- No handoff from a standalone online reducer (`run_online_reducer.py`).
- No automatic queueing or running.

## Left to the builder

- Signal and method names, the message wording, the menu placement details.
- How the dashboard receives the payload (a method on the main window is fine).
