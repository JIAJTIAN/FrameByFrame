# Sample roles from the sample-stage positions CSV

## Intent

The sample-stage app (ASWAXS_Sample_View) saves the position list the scan runs over:
`name, s_x, s_y, s_z, role, layout, group, solvent_group, note`. The Task Builder's
sample-role step should read that file, so GC / Air / Empty groups and the
sample/solvent pairs come from the list built at the beamline instead of being
retyped. Goal: no retyping, no group-number mistakes.

## Decisions (user)

- The role is taken from the CSV's `role` column. Users fill roles in the CSV when
  they use this route; FrameByFrame does not guess roles from names.
- Nothing is applied until the user presses OK in the Visual Rack Builder.

## Approaches considered

1. **Load into the Visual Rack Builder (picked).** The CSV fills the rack; the user
   reviews and edits it there; OK fills the Task Builder like today. Reuses the
   existing review screen and its result path.
2. Fill the Task Builder fields directly from the CSV. Faster, but the user never
   sees the rack, and errors in the CSV go straight into the task.
3. Store the CSV path in the task and resolve roles at run time. Couples the
   reduction to an external file that can change after the run.

## Design

- **Group = row.** Row *n* of the CSV is group *n* (the plan visits the rows in
  order). The `group` column is not used for numbering; a numeric `group` that
  disagrees with the row number gives a warning.
- **Role**, case-insensitive: Sample, Solvent, GC, Air, Empty, Skip map one-to-one.
  Blank → Sample (the sample-stage app's own default). Its other roles (Standard,
  Background, Inlet, Outlet, Channel, Observation, Interpolated) → Skip, with a
  warning that counts them.
- **Name** → slot name, which becomes the output name for samples.
- **solvent_group**: a number is a group number; text matching another row's name
  (case-insensitive) is that row's group; blank → 0 ("nearest solvent", the rack
  builder's existing rule); anything else → 0 with a warning.
- **Reducer Pairs export** (`name, sample_group, solvent_group, …`) is also accepted:
  each row is placed at its `sample_group`; other groups stay as they are in the
  rack.
- **Row count ≠ task group count:** the rack keeps the task's group count; extra
  rows are dropped and missing groups become Skip; a warning says so.
- UTF-8 with or without BOM; the CSV is only read.
- **Where:** Visual Rack Builder File menu → "Load Positions CSV…", and a
  "Load Positions CSV…" button next to "Visual Rack Builder" on the samples page,
  which opens the rack builder already filled from the file.
- Warnings are shown in one message box after loading.
- Parsing lives in a Qt-free module (`tools/rack_builder/positions_csv.py`).

## Non-goals

- No change to the sample-stage app, the plan, or the reduction.
- No role guessing from names.

## Left to the builder

- Start folder of the file dialog, message wording, test layout.
- Version: 6.19.0 (the monitor-offset work moves to the next minor).
