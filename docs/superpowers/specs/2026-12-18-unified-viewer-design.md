# Unified viewer: online live view + HDF5 I-q viewer in one window

Date: 2026-12-18. Status: design, awaiting user approval. Target release: 6.22.0 (FrameByFrame is main-only; bump
`src/aswaxs_live/__init__.py`).

## Intent and the why

At the beamline the user switches between two tools that show the same kind of thing:

- the **Online 1-D Reducer** (`tools/online_reducer/app.py` + `workspace.py`) shows curves as they arrive over ZMQ,
  grouped by plan, SAXS/WAXS paired by file name. It cannot average or subtract.
- the **I-q Viewer** (`tools/iq_viewer/viewer.py`, `H5IqViewerDialog`, opened from the Dashboard with Ctrl+I) can
  subtract a background, propagate errors, export and show metadata, but only understands the `analysis.h5` layout
  (`discover_iq_curves` finds zero curves in a `frames_1d` file or a raw detector file).

The user wants quick checks during and after a measurement without the offline pipeline: average a few frames,
subtract a background (buffer, empty cell, air) picked from anywhere, and keep the result to compare. In their words:
two lists, "1 list online raw data list, another list is the user processed list which contains cache of user
averaged or background subtracted data. We have the same option of select background and you can select background
in either list to use. Then you plot anything else will subtract this until you clear the background." Then: "combine
this app with the HDF viewer. remove the restriction of only works on analysis.h5 file. Be smart, raw hdf can be
loaded too", and "since online reducer has the poni and mask file, when load raw file it requires a 1d reduction and
grab cache". The user agreed to the one-window layout below.

Success: one window where any HDF5 the user has (live stream, `frames_1d` history, `analysis.h5`, or a raw detector
frame) becomes curves they can plot, average, background-subtract and keep, with the same subtraction rules the I-q
viewer already uses.

## Goals

1. One window, reached from both today's entry points ("Online 1-D Reducer" and "I-q Viewer"/Ctrl+I).
2. Three sources of curves in stacked lists on the left: **Live**, **Files**, **Processed**.
3. Files accepts any HDF5 and works out what it is: `analysis.h5` (and other files `discover_iq_curves` understands),
   `frames_1d` plan files, raw detector frames.
4. Raw frames become curves by 1-D integration with the online setup's PONI/mask, cached so the second look is free.
5. Average and background subtraction on any selection; results go to the Processed list and can be saved.
6. A background chosen once applies to every plot (including Follow Latest) until cleared.

## Non-goals

- Not a replacement for the offline pipeline (no solvent-scale α fit, no GC absolute scaling, no stitching,
  no energy-trend outlier filter). Processed curves are quick looks.
- No editing of `analysis.h5` files or task files.
- No new integration engine: reuse the online reducer's calibration and pyFAI path.
- No merging of SAXS and WAXS into one stitched curve here.

## Anti-goals (failure even if it works)

- Writing into a raw detector file, or anywhere inside a raw data folder (memory rule: user data on E:/Y:/Z:/Box is
  read-only; raw HDF5 always opened read-only).
- The live stream stalling or dropping frames because the user is averaging or integrating raw files. Live reduction
  keeps its own engine thread; viewer work runs elsewhere.
- Silently mixing incompatible curves: averaging SAXS with WAXS, averaging different energies, or subtracting with
  a background on another detector, without telling the user.
- Losing today's behaviour of either tool: everything the Online Reducer and the I-q Viewer do now must still work
  (existing tests stay green).
- Importing PyQt5/PyQt6 alongside PySide6.

## Constraints

- PySide6 only (via `aswaxs_live.app.qt`); pydm-env; `pip --no-deps`.
- Raw detector HDF5 opened read-only (`h5py.File(path, "r")`), always.
- Never publish to production ZMQ/Kafka; tests use local sockets or none.
- Do not modify `ASWAXS_reduction_pipeline_v5`.
- Memory: `LOADED_CURVE_LIMIT`/trim behaviour of `OnlineCurveStore` (6.21.1) must keep holding with the new lists.
- Tests are real offscreen probes (no mocks of h5py/pyFAI); files created in tmp dirs.

## Approaches considered

1. **One window (chosen).** The online reducer's MainWindow becomes the unified window; the I-q viewer's list,
   subtraction and export become parts of it; the Setup/Start panel folds away when not listening. One selection model,
   one background, one plot. Cost: the biggest refactor (viewer.py is 2467 lines, workspace.py 1021); both entry
   points must open the same thing.
2. **Two windows sharing parts.** Keep both windows, extract shared widgets (Processed list, background bar). Less
   refactor, but the user still switches windows and a background picked in one cannot apply to curves in the other,
   which is the main thing they asked for.
3. **Add Processed list to the online window only, leave the I-q viewer alone.** Smallest, but drops the request to
   load `analysis.h5` and raw files alongside live data.

The user agreed to approach 1.

## The design (as agreed)

### Window and entry points

- "Online 1-D Reducer" (Dashboard menu, `dashboard.open_online_reducer`, and `online_reducer.app:main`) and
  "I-q Viewer" (`dashboard.open_h5_iq_viewer`, `open_h5_iq_viewer_for_task`, Ctrl+I) open the same window.
- From the Dashboard with a task selected, the window opens with that task's output files already in Files (today's
  `open_h5_iq_viewer_for_task` behaviour).
- The live Setup/Start panel (calibrations, ZMQ endpoint, monitor) is a collapsible section. Collapsed by default when
  opened as the I-q Viewer; expanded when opened as the Online Reducer. Listening works the same as today.

Sketch:

```
+-------------------------------------------------------------------------------+
| [> Live setup: SAXS+WAXS  tcp://...  Start/Stop]                     (folds)  |
+---------------------------+---------------------------------------------------+
| LIVE        [Follow ✓]    | [I-q Curves] [Detector Images] [Frame QC] [HDF5]  |
|  S0412  Er_10keV  ...     |                                                   |
|   row  SAXS  WAXS         |            plot                                   |
| FILES       [Open…]       |                                                   |
|  Er_analysis.h5 (tree)    |                                                   |
|  raw/Er_1/  SAXS WAXS     |                                                   |
|                           |                                                   |
| PROCESSED   [Save…]       |  cursor: q=… I=…                                  |
|  avg(S0412 r1-r5) SAXS    +---------------------------------------------------+
|  S0412 r3 − bkg           | Background: avg(water r1-r10) ×0.99  [Clear]      |
| [Plot][Background][Average][Subtract & Keep][Export]                          |
+-------------------------------------------------------------------------------+
```

### Left side: three stacked lists

- **Live**: today's plan tree (plans, rows with SAXS/WAXS cells, "—" for a missing partner, Follow Latest),
  including today's saved history (`HistoryIndex`, auto-reloaded at startup in both entry modes) and any
  `frames_1d` plan file the user opens: a `frames_1d` file always lands here, never in Files. One
  `OnlineCurveStore`, so the 6.21.1 `LOADED_CURVE_LIMIT` trimming covers it unchanged. A plan file that the live
  reducer in this process is still writing is read under `curve_file_lock`, as today.
- **Files**: anything else opened with "Open…" or dropped in. Each file is shown by what it is:
  - `analysis.h5` (or any layout `discover_iq_curves` understands): today's I-q viewer section tree.
  - Raw detector frames (a file or a folder): grouped by folder; SAXS/WAXS paired by name with `pair_key`.
    Each row shows whether it is already reduced (cached) or not yet.
  - A file that is none of these: listed greyed with the reason; the HDF5 Metadata tab can still show it.
- The user's stated use (2026-12-18): mainly reduced data (`analysis.h5`) and the current live cache; old raw data
  is rare. Raw-file support is the lowest-priority part and is built last.
- **Processed**: curves made in this session by Average or Subtract & Keep. Each entry remembers its inputs
  (labels and source paths), the background and factor, and the detector.

### Selection and actions

- One selection across all three lists (selecting in one list does not clear another; Plot plots everything selected).
- **Plot**: plots the selection. If a background is set, each plotted curve is shown background-subtracted.
- **Background**: sets the selected curve(s) (from any list) as the background. Factor default 0.99, editable.
  Shown in a bar under the plot with Clear. Applies to every later plot, including Follow Latest, until cleared.
  Background slots are keyed by curve kind: SAXS, WAXS, Combined (stitched `analysis.h5` curves). Picking a SAXS and
  a WAXS curve together fills both slots. A curve uses the slot of its own kind; if that slot is empty and exactly one
  other slot is filled, that background is used (interpolated onto the curve's q, as the I-q viewer does today) with a
  note. This keeps today's single-background behaviour (stitched solvent minus stitched sample, or any one
  background for everything) working.
- **Normalization mismatch**: every curve carries a level tag: `monitor` (Live, `frames_1d`, raw: I/monitor) or
  `corrected`/`absolute` (`analysis.h5` processing steps, final results, CF/t-scaled). Subtracting or averaging
  across levels is allowed (quick look) but shows a warning in the background bar / message naming both levels.
  The "Absolute scale" option applies only to `analysis.h5` curves, as today.
- **Follow Latest**: following replaces only the Live part of the plot; selected Files and Processed curves stay
  overlaid (for comparison). Selecting in Files or Processed does not pause following; selecting in Live pauses it,
  as today.
- **Average**: averages the selection per detector into one Processed entry per detector. Curves are put on a shared
  q grid; refused (with a message naming the curves) if their integration energies differ. Error:
  $$\sigma_{\bar I}(q) = \frac{1}{N}\sqrt{\sum_{i=1}^{N} \sigma_i(q)^2}$$
- **Subtract & Keep**: makes Processed entries of the selection minus the background
  (same rule and error propagation as the I-q viewer's `_subtract_background_curve`).
- **Export**: same formats as today's I-q viewer export.
- **Retired** (user decision 2026-12-18): the I-q viewer's sample–background pair table (Add Pair, Plot Pair Outputs,
  Export Pair Outputs, per-row factor). Subtract & Keep + Processed + Export replace it. Its tests are removed or
  rewritten against Subtract & Keep.
- **Save Processed…**: writes the Processed list to one HDF5 file that Files can reopen.
- Reuse from the I-q viewer: subtraction and error propagation, hollow |I| markers for I ≤ 0 on log axes with the
  count and q range (6.21.4), the "background already subtracted" note, cursor readout.

### Raw frames

- If a raw frame has a matching `frames_1d` row (same source name and size, `source_name`/`source_size`), use it.
- Otherwise integrate with the online setup's PONI/mask for that detector. Detector is detected from the folder name
  or the image size. If the calibration is missing or its size does not match the image, ask once (PONI + mask) and
  remember for the session.
- The result is cached **on this PC only** (user decision 2026-12-18), in `frames_1d` format under
  `%LOCALAPPDATA%/FrameByFrame/frames_1d_cache/`, keyed by raw path, size and mtime plus the
  `CalibrationFingerprint`, so it is not integrated twice. Nothing is written near the data; the offline pipeline
  does not reuse these.
- Monitor for raw files: SPDS if a partner-detector file with the same name exists (SAXS+WAXS measurement),
  otherwise the beam-stop default for that detector (`default_monitor_key`), matching the 6.21.1 rule. Shown in the
  row tooltip.
- Raw files are opened read-only.

### Right-side tabs

- **I-q Curves**: the plot.
- **Detector Images**: the live image as today, or the selected raw frame (with the 6.17 range and 6.19 mask options).
- **Frame Stability QC**: today's QC, for frame-level curves (Live, `frames_1d`, raw).
- **HDF5 Metadata**: today's `H5MetadataPanel` for the file of the selected item.

## My calls (not discussed; the user can overrule)

1. Saved `frames_1d` history stays in Live (one curve store); Files is for `analysis.h5` and raw.
2. Processed curves are kept for the session only, unless saved. Closing the window asks if unsaved Processed curves
   exist.
3. Background slots per kind (SAXS/WAXS/Combined) with the single-other-slot fallback; normalization mismatch warns,
   never refuses; Follow Latest keeps Files/Processed curves overlaid (all described above).
4. Average on a shared q grid = the first curve's grid; refuse when q ranges do not overlap.
5. "Same energy" = equal within 0.5 eV.
6. The window class lives in a new `tools/viewer/` package; `online_reducer.app.main` and
   `iq_viewer.H5IqViewerDialog` stay as entry points. The Dashboard's calls (`open_file`, `open_metadata_tab`,
   opening with a task's files) keep working. Existing tests may be edited to follow widgets that moved (attribute
   names, QDialog → QMainWindow), but what they assert about behaviour stays; no compatibility facade forwarding
   private attribute names.
7. Raw-file monitor inferred from whether a partner file exists (above).

## Related goal (separate project, not in this build)

The user's wider goal: a smooth flow from the manual sample list in the sample-station app, into the Bluesky run
metadata (`md`), into FrameByFrame, which fills in sample information automatically. That is designed separately
(positions-CSV import, Online → Task Builder). This viewer must not block it: the Live plan model should have a place for the
plan's start-document metadata (today `ZmqReceiver.plan_started` forwards only detector and scan_id; widening that
signal is part of the other project), so that once sample names and roles arrive in `md`, the Live list
can show sample names instead of scan numbers and a curve whose role is solvent/buffer can be offered as the
background. No `md` parsing is built here.

## Left to the builder

- How to split viewer.py and workspace.py into parts, and the order of steps, provided every step leaves both entry
  points working and the test suite green.
- The Processed-file HDF5 layout (must reopen in Files, and record inputs, background and factor).
- Which thread runs raw integration (not the live engine thread; a QThreadPool runner is fine).
- Widget details: splitter sizes, icons, shortcuts, context menus.
