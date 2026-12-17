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

- **Comment lines (user).** The CSV keeps only measurement positions; anything else is
  commented out with `#`. Lines starting with `#` are ignored, except that before a
  header has been found a `#` line naming `x`/`s_x` and `y`/`s_y` columns is the header
  (the sample-stage app's own reader does the same). Row numbers count uncommented
  data rows only.
- **New group numbers (user).** CSV row numbers are not group numbers. Rows whose
  role is Skip, Inlet, Outlet, Channel, Observation or Interpolated are not measured
  and get no group. The remaining rows are numbered 1, 2, 3… in CSV order. The
  rack and the Task Builder's group count become that number. An uncommented row with
  one of those roles also gets a warning ("row N is Inlet: comment it out if it is not
  measured"), since the plan would still move there if it is in the form; the load message
  says when it changes (e.g. "15 groups from 17 rows; group count 13 → 15").
- **Role**, case-insensitive: Sample, Solvent, GC, Air, Empty map one-to-one.
  Blank → Sample (the sample-stage app's own default). Standard and Background
  get a group number with role Skip, and a warning counts them.
- **Name** → slot name, which becomes the output name for samples.
- **solvent_group**, resolved to the new group number:
  - text matching another row's name (case-insensitive) → that row's group;
  - a number matching another row's `group` column → that row's group;
  - any other number → CSV row number (1-based, data rows);
  - blank → 0 ("nearest solvent", the rack builder's existing rule);
  - a reference to a left-out row, or to nothing → 0, with a warning.
  The `group` column is otherwise only a label.
- **Reducer Pairs export** (`name, sample_group, solvent_group, …`) is also accepted.
  Its numbers are already group numbers: each row is placed at its `sample_group`,
  other groups stay as they are in the rack, and the group count is unchanged
  unless a number exceeds it.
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
- Version: 6.20.0 (6.19.0 is the online image Mask option; monitor-offset work moves to the next minor).
