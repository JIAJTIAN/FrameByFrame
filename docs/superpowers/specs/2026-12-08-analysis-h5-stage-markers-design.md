# analysis.h5 stage markers: design

Date: 2026-12-08 · Status: draft for approval

## Intent

An analysis.h5 file is mostly a **record**: what was done to the raw data,
with which inputs, plus a metadata check. All results trace back to the raw
detector files.

When the offline queue runs a task whose analysis files already exist, it
reads that record and **continues from the file**: stages marked done are
kept as they are, and only stages that are not done yet are run.

A finished stage is **never redone automatically**: not for a newer
software version, not for a changed method, not when today's task settings
differ from the record. Differences are reported as warnings. Whoever wants
a new version runs "Redo analysis" on the task, which rebuilds everything
from raw (today's behaviour).

Older files are kept as they are. Their stages are treated as done with
unknown details.

## Goals

- Every stage group in analysis.h5 says whether it finished, what inputs
  produced it, and which software and method version made it.
- A queue run continues from the file: done stages are skipped, missing or
  unfinished stages are run. The expensive one is per-detector reduction.
- When today's task settings differ from a done stage's record, the run
  keeps the stage and warns, naming each difference
  (e.g. `background: file used empty_group 3, task says 4; redo analysis to apply`).
- "Redo analysis" still rebuilds a task from raw on request.
- Older analysis files keep working without any conversion.

## Non-goals

- Automatic redo of any finished stage, for any reason.
- Converting or migrating older analysis files.
- Resuming inside a stage (e.g. halfway through a reduction's frames).
- Changing frame-integration reuse: the online `*_frames_1d.h5` files keep
  their own calibration fingerprint and reuse rule.
- Changing the online reducer or the external XAnoS/XModFit tools.

## Anti-goals (failure even if it "works")

- A stage marked done when its write crashed halfway.
- Changing a finished result without the user asking.
- A settings difference that goes unreported.
- A queue run that stalls waiting for a decision.

## Constraints

- Raw detector HDF5 files are opened read-only, always.
- PySide6 only in first-party GUI processes; no PyQt5 import.
- Do not modify `ASWAXS_reduction_pipeline_v5`.
- Tests use pydm-env and real HDF5 files in temporary folders; never write
  into the original data on Y: or E:.

## How the files are laid out today

- Per detector: `<output>/<detector>/<task>_<detector>_analysis.h5`, written
  by the `aswaxs_sequence` subprocess the queue starts for each detector. In
  the queue this subprocess gets no air/empty/GC groups, so the file holds
  **reduction** only: `entry/data_reference`, `entry/process_01_reduction`
  (group averages + frame filter log) and frame stability results.
- Per task: `<output>/<task>_analysis.h5` (the "combined" file).
  - Two detectors: `entry/stitched_averages` (from `update_live_stitched_averages`),
    then `write_stitched_asaxs_outputs` builds all corrections in one
    computation and writes `process_02_background_subtraction`,
    `process_03_glassy_carbon_normalization`, the named ASAXS output groups
    and the legacy final group, and exports the XAnoS `.dat` files.
  - One detector: the detector file is copied to the combined path, then the
    same correction step runs on it.
  - SAXS-only mode: stitching (or copy), then XAnoS export, no corrections.
  - `entry/task` records the task description and wall time.
- Re-running a stage writer adds `<stage>_v002`, `_v003`, …; readers use the
  latest. Every queue run currently deletes all task outputs first
  (`_prepare_restart_outputs` in queue.py), so nothing is ever reused.

## Approaches considered

1. **Markers on the existing stage groups (chosen by the user).** Each stage
   group gets its status and input record as attributes, written last,
   after its data. The record lives next to the data it describes, so the
   two cannot disagree. Small change: the writers exist.
2. **A separate stage table** (`entry/stages`) pointing at the data groups.
   One place to read, but two records to keep consistent; a crash between
   writing data and updating the table leaves them disagreeing. Rejected.
3. **A sidecar JSON next to the file.** Rejected: analysis.h5 itself is the
   record.

Decided along the way (user): on a settings difference, keep the file and
warn (rejected: redo automatically; stop the task and flag it).

## Design

### Stages and where they live

| Stage | File | Group carrying the marker |
|---|---|---|
| reduction | per-detector file | `entry/process_01_reduction` |
| stitching | combined file (two detectors) | `entry/stitched_averages` |
| corrections | combined file | `entry/process_02_background_subtraction`, `entry/process_03_glassy_carbon_normalization`, and the ASAXS output groups |
| xanos export | `.dat` files | not a stage: written whenever corrections are written, or when any expected `.dat` file is missing |

In one-detector mode the combined file's copied `process_01_reduction`
keeps the detector's marker. SAXS-only tasks have no corrections stage.

Corrections come out of one computation (`build_final_outputs_for_h5`), so
they are one decision: each correction group gets a marker, and the step
counts as done only when all of its groups are done.

### The marker

Attributes on the stage group, written as the **last** operation of the
stage, after all of its datasets are written:

- `stage_status = "done"`
- `stage_name` (e.g. `"reduction"`)
- `stage_method_version`: integer constant per stage in code, starting at 1;
  raised by a developer when the stage's math changes. Informational.
- `software_version`: the FrameByFrame package version. Informational.
- `input_record`: canonical JSON (sorted keys) of every input that can
  change the stage's numbers. Human-readable; this is the metadata check.
- `finished_at`: ISO time.

A group without `stage_status == "done"` is unfinished, whatever data it
holds, so a crash halfway never looks finished.

### What goes into each input record

Rule: every value that can change the stage's output numbers, and nothing
else (output folders, job counts and GUI state stay out).

- **reduction**: the raw files as `(experiment folder name, file name, size
  in bytes)` in order *(designer's call; only used for warnings now)*;
  dataset path; PONI sha256; mask sha256; npt; unit; monitor key;
  num_energies, num_groups, num_frames; outlier z-max; energy stabilization
  tolerance.
- **stitching**: each detector's reduction `input_record` (or its sha256);
  stitching parameters.
- **corrections**: the record of the stage they read (stitching, or the
  single detector's reduction); air, empty and GC groups; capillary and GC
  thickness; GC q range; GC reference; ASAXS pairs; fluorescence settings.

### File format version

The file root gets `analysis_format_version = 1`.

- Missing → an older file. Every stage group present is treated as done
  with unknown inputs; there is nothing to compare, so no warning except
  one line: `older analysis file: stages kept, inputs not recorded`.
- Greater than this software knows → leave the file untouched, skip the
  task's stages that would write to it, and warn
  `written by newer FrameByFrame; redo analysis or update the software`.

### A queue run (default: continue)

For each task:

1. For each active detector: if its file has `process_01_reduction` done
   (or is an older file containing it), skip the reducer subprocess;
   otherwise run it as today.
2. Two detectors: if the combined file has stitching done, keep it; else
   stitch. A newly reduced detector does not trigger a re-stitch of a done
   stitching stage (no automatic redo); it produces a warning, since the
   stitching record no longer matches that detector's reduction record.
3. Corrections (ASAXS modes): if done, keep them; else run them on the
   stored earlier stage. Write the XAnoS export if corrections were written
   or any expected `.dat` file is missing.
4. Compare each kept stage's `input_record` with the record today's task
   would produce. For each difference, warn with the key, the file's value
   and the task's value. Warnings go to the queue log, and the task's
   status shows that it finished with warnings.
5. Always rewrite `entry/task`.

An unfinished stage group (no done marker, e.g. after a crash) is removed
and that stage runs again, along with any later stage that is not done.

### Redo analysis

The explicit restart action keeps today's behaviour: delete the task's
outputs (`_prepare_restart_outputs`) and run everything from raw, writing
fresh files with markers. Only this path ever replaces a finished stage.
Builder's call how a normal run and a redo are told apart in the code and
the GUI.

### Versioned groups

New files have one group per stage; `_v002`-style versions are no longer
created (a finished stage is never rewritten in place, and a redo starts a
fresh file). Readers keep their latest-name lookup so older files with
`_vNNN` groups still read correctly.

### History

A string dataset `entry/history` gets one line each time a stage is
written: time, stage, `done`, software version. Kept stages are logged in
the queue log only, so history grows only when results are written.

## Left to the builder

- The exact list of reducer CLI arguments in the reduction record (apply
  the rule above to `aswaxs_sequence`'s arguments).
- How the copied/stitched data and markers in the combined file are
  written so the marker stays last.
- How a normal run and "Redo analysis" are distinguished in code and GUI.
- How "finished with warnings" appears in the queue table.
- Whether other writers (`pipeline.py`, `live.py`) also write markers; at
  minimum they must keep working, and their files read as older files.
