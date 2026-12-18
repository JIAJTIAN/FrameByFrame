# Unified Viewer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One window (the online reducer's MainWindow) that lists Live, Files and Processed curves, plots any
selection with one background, averages and subtracts into a Processed list, and opens analysis.h5, frames_1d and
raw detector files.

**Architecture:** Pure curve logic (`ViewCurve`, background slots, average, subtract) and plotting move into a new
`tools/viewer/` package. The I-q viewer's file half becomes `FilesPanel`, embedded in `OnlineAnalysisWorkspace`
beside the Live tree and a new Processed panel; the workspace's plot becomes the single plot. `H5IqViewerDialog`
and its pair table are removed; the Dashboard opens the one window for both entry points.

**Tech Stack:** Python 3.11, PySide6 (via `aswaxs_live.app.qt`), h5py, numpy, matplotlib (qtagg), pyFAI
(through `aswaxs_live.reduction.aswaxs_sequence`). pytest offscreen.

**Spec:** `docs/superpowers/specs/2026-12-18-unified-viewer-design.md`

## Global Constraints

- PySide6 only: every test file imports `aswaxs_live.app.qt` before matplotlib's Qt backend.
- Raw detector HDF5 opened only with `h5py.File(path, "r")` (or via `aswaxs_sequence.read_frame_inputs`).
- Raw-integration cache only under `%LOCALAPPDATA%/FrameByFrame/frames_1d_cache/` (tests pass a tmp dir); never write
  next to data.
- Never publish to production ZMQ/Kafka; no ZMQ in these tests.
- Do not modify `ASWAXS_reduction_pipeline_v5`.
- Background factor default 0.99. Same energy = within 0.5 eV (0.0005 keV).
- Average error: $\sigma_{\bar I}=\frac{1}{N}\sqrt{\sum_i\sigma_i^2}$; subtraction error as `_subtract_background_curve`.
- 6.21.1 memory trimming (`store.trim_loaded(keep=self._plotted)`) must still run on every plot.
- Version 6.22.0 in `src/aswaxs_live/__init__.py`; main-only; commit per task; no push.
- Python: `C:/Users/jiajtian/AppData/Local/anaconda3/envs/pydm-env/python.exe`; tests:
  `QT_QPA_PLATFORM=offscreen <py> -m pytest -q -p no:warnings tests`.

## Review Focus

1. A background of one kind and a curve of another (SAXS bg, WAXS curve, no WAXS slot) — must use the single
   filled slot with a note, never silently skip or crash.
2. Follow Latest running while Files/Processed curves are selected — live pair replaces only the Live curves; the
   overlay stays; background still applied.
3. Averaging curves with non-overlapping q or different energies — refused with a message naming the curves.
4. A raw file whose image size does not match the PONI/mask — asks for a calibration, never integrates with the
   wrong mask; raw file never opened writable.
5. Old curves read back from disk for plotting are trimmed afterwards (memory) even when Files/Processed curves are
   in the same plot.

---

### Task 1: Curve model, background slots, average, subtract

**Files:**
- Create: `src/aswaxs_live/tools/viewer/__init__.py`, `src/aswaxs_live/tools/viewer/curves.py`
- Modify: `src/aswaxs_live/tools/iq_viewer/viewer.py` (import `interpolate_to_q`, `subtract_background_curve` from
  curves; keep the old private names as aliases)
- Test: `tests/test_viewer_curves.py`

**Interfaces:**
- Produces:
  - `KINDS = ("SAXS", "WAXS", "Combined")`; `LEVEL_MONITOR = "monitor"`, `LEVEL_ANALYSIS = "analysis"`, `LEVEL_MIXED = "mixed"`
  - `@dataclass(frozen=True) class ViewCurve: label: str; q: np.ndarray; intensity: np.ndarray; sigma: np.ndarray | None; kind: str; level: str; energy_kev: float | None = None; origin: str = ""  # "live" | "files" | "processed" | "raw"; source_path: str = ""; inputs: tuple[str, ...] = (); background_label: str = ""; background_factor: float | None = None; absolute_scale: float | None = None  # CF/t, applied at draw time; record: object | None = None  # H5CurveRecord for Files curves`
  - `kind_for_detector(detector: str) -> str` ("Pil300K"→"SAXS", "Eig1M"→"WAXS")
  - `class BackgroundSlots: factor: float = 0.99; set(curves: list[ViewCurve]) -> None` (one per kind, last wins);
    `clear() -> None`; `is_empty -> bool`; `for_curve(curve) -> tuple[ViewCurve | None, str]` (own kind; else the
    single filled slot with note "WAXS curve uses the SAXS background (no WAXS background set)"; else `(None, note)`);
    `label() -> str` for the bar.
  - `level_note(levels: set[str]) -> str` ("" when one level; else the warning naming the levels).
  - `subtract(curve, background, factor) -> ViewCurve` (label `"{label} - {factor:.5g} x {bg.label}"`,
    `background_label`, `background_factor`, level merged, `inputs=(curve.label,)`)
  - `class AverageError(ValueError)`; `average(curves: list[ViewCurve]) -> list[ViewCurve]` one per kind, on the
    first curve's q restricted to the overlap of all q ranges; label `"avg of N: {first} … {last}"`.

- [ ] **Step 1: Write the failing tests** — `test_slots_use_own_kind`, `test_slots_fall_back_to_single_slot_with_note`
  (SAXS bg only, WAXS curve → SAXS bg, note contains "SAXS background"), `test_slots_two_filled_other_kind_none`
  (SAXS+WAXS filled, Combined curve → `(None, note)`), `test_subtract_propagates_sigma` (I=10, σ=1; bg I=4, σ=2,
  factor 0.5 → I=8, σ=√2), `test_average_sigma_rule` (3 curves σ=3 → σ=√27/3), `test_average_refuses_energy`
  (10.000 vs 10.001 keV raises `AverageError` naming both labels; 10.0000 vs 10.0004 ok),
  `test_average_refuses_no_overlap`, `test_average_splits_by_kind` (2 SAXS + 2 WAXS → 2 curves),
  `test_level_note_mixed` (`{"monitor","analysis"}` → contains "I/monitor").
- [ ] **Step 2: Run** `... pytest tests/test_viewer_curves.py -q` → FAIL (module missing).
- [ ] **Step 3: Implement** `curves.py` (move `_interpolate_to_q`/`_subtract_background_curve` bodies here as
  `interpolate_to_q`/`subtract_background_curve`; viewer.py imports them under the old names).
- [ ] **Step 4: Run** the new tests and `tests/test_iq_viewer_*.py` → PASS.
- [ ] **Step 5: Commit** `viewer: curve model, background slots, average and subtract`.

### Task 2: Shared plotting

**Files:**
- Create: `src/aswaxs_live/tools/viewer/plotting.py`
- Test: `tests/test_viewer_plotting.py`

**Interfaces:**
- Consumes: `ViewCurve`.
- Produces: `@dataclass class PlotOptions: log_q=True; log_i=True; errors=False; legend=True; absolute=False`;
  `@dataclass class PlotReport: plotted: int; hidden_note: str; notes: list[str]; points: list` (points for the
  cursor nearest-point readout); `draw_curves(axis, curves: list[ViewCurve], options: PlotOptions,
  backgrounds: BackgroundSlots | None = None) -> PlotReport`. Background applied via `slots.for_curve` +
  `subtract`; then `absolute_scale` multiplied when `options.absolute` (unscaled curves get " (no CF)" and a note);
  negatives on log I drawn as hollow |I| markers labelled `_{label} (I < 0)` (port of `_plot_curve`, `_HiddenPoints`,
  `_plot_error_bars`, `_apply_iq_axes_style`, `_publication_color` from viewer.py — import, do not copy, the helpers
  that stay in viewer.py). Adds `level_note` of the plotted set plus the background, and `_subtracted_twice_note`
  for Files curves whose record `_background_already_subtracted`.

- [ ] **Step 1: Failing tests** — `test_negative_points_hollow_markers` (curve minus bigger bg on log I: a Line2D
  with `markerfacecolor == "none"` and `report.hidden_note` mentions the count), `test_absolute_applied_after_subtraction`
  (absolute_scale 2, bg 1, I 3 → plotted 4), `test_mixed_levels_note` (live curve + analysis bg → note).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `plotting.py`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `viewer: shared I-q plotting with background slots`.

### Task 3: File kinds and Processed file

**Files:**
- Create: `src/aswaxs_live/tools/viewer/file_kind.py`, `src/aswaxs_live/tools/viewer/processed_file.py`
- Test: `tests/test_viewer_files.py`

**Interfaces:**
- Produces:
  - `FILE_ANALYSIS, FILE_FRAMES_1D, FILE_RAW, FILE_PROCESSED, FILE_UNKNOWN`; `classify_h5(path) -> tuple[str, str]`
    (kind, reason). Order: `entry/frames_1d` → frames_1d; root attr `fbf_processed == 1` → processed; any curve from
    `discover_iq_curves` → analysis; dataset at the online default `dataset_path` (`OnlineConfig().dataset_path`)
    with ndim ≥ 2 → raw; else unknown with reason. Opens read-only.
  - `save_processed(path, curves: list[ViewCurve]) -> None`; `load_processed(path) -> list[ViewCurve]` (origin
    "processed"). Layout (builder's choice within): one group per curve under `/processed/NNN` with `q`, `I`,
    optional `sigma`, attrs `label, kind, level, energy_kev, inputs (JSON), background_label, background_factor,
    source_path`; root attr `fbf_processed = 1`.
- [ ] **Step 1: Failing tests** — `test_classify_each_kind` (write a tiny frames_1d via `FrameCurveWriter`, a
  processed file, a combined analysis file via the `_combined` helper of `test_asaxs_reference_curves`, a raw file
  via `_raw` of `test_online_history`, and an empty h5 → unknown), `test_processed_round_trip` (sigma None kept,
  inputs and factor kept).
- [ ] **Step 2–4:** run → FAIL, implement, run → PASS.
- [ ] **Step 5: Commit** `viewer: HDF5 file kinds and Processed file`.

### Task 4: FilesPanel (the I-q viewer's file half)

**Files:**
- Create: `src/aswaxs_live/tools/viewer/files_panel.py`
- Modify: `src/aswaxs_live/tools/iq_viewer/viewer.py` (dialog unchanged for now; module helpers reused)
- Test: `tests/test_viewer_files_panel.py`; port the record/tree assertions of `test_iq_viewer_grouped_tree.py`,
  `test_iq_viewer_multi_file.py`, `test_iq_viewer_remove.py` to it (Task 6 deletes the old files).

**Interfaces:**
- Consumes: `classify_h5`, `load_processed`, viewer helpers (`H5CurveLoadWorker`, `curve_tree_place`,
  `_with_file_labels`, `_fold_single_curve_nodes`, `_label_node_counts`, `_curve_matches_source`,
  `_read_curve_from_h5_path`, `curve_cf_thickness`, `SOURCE_FILTERS`).
- Produces: `class FilesPanel(QtWidgets.QWidget)` with
  - signals `selection_changed()`, `plan_files_opened(list)` (frames_1d paths → Live), `processed_opened(list)`
    (ViewCurves → Processed), `metadata_requested(str)`, `activated()` (double-click → plot);
  - attributes `curves: list[H5CurveRecord]`, `curve_list` (QTreeWidget), `source_combo`, `filter_edit`,
    `files_label`, `sources: list[Path]`;
  - methods `add_files(paths: list[Path]) -> None` (classifies; analysis files load as today; frames_1d → signal;
    processed → signal; raw → `raw_files_found(list)` signal, used by Task 7; unknown → status note),
    `wait_for_loads(timeout_ms=10000) -> bool`, `selected_records() -> list[H5CurveRecord]`,
    `selected_curves() -> list[ViewCurve]` (origin "files", level analysis, kind from `_curve_matches_source`
    combined/saxs/waxs, `absolute_scale` = CF/t or None, `record` set), `curve_for_record(record) -> ViewCurve`,
    `remove_selected_curves()`, `remove_selected_files()`, `clear_selection()`, `select_records(records)`.
- [ ] **Step 1: Failing tests** — ported tree/multi-file/remove tests against `FilesPanel`, plus
  `test_frames_1d_goes_to_live` (signal carries the path) and `test_selected_curves_kind_and_scale`.
- [ ] **Step 2–4:** FAIL → implement by moving the dialog's file-loading/tree/filter/remove code into the panel
  (the dialog keeps working until Task 6) → PASS.
- [ ] **Step 5: Commit** `viewer: FilesPanel lists analysis/frames_1d/processed files`.

### Task 5: One workspace: Live + Files + Processed, background bar, actions

**Files:**
- Create: `src/aswaxs_live/tools/viewer/processed_panel.py`
- Modify: `src/aswaxs_live/tools/online_reducer/workspace.py`
- Test: `tests/test_viewer_workspace.py`

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces:
  - `class ProcessedPanel(QtWidgets.QWidget)`: `curves: list[ViewCurve]`, `tree` (QTreeWidget, one row per curve,
    tooltip = inputs/background/factor), `add(curves)`, `selected_curves()`, `remove_selected()`, `unsaved -> bool`,
    `save(path)`, `open(path)`, signal `selection_changed()`.
  - Workspace: `self.files_panel`, `self.processed_panel`, `self.backgrounds: BackgroundSlots`,
    `self.background_factor_spin`, `self.background_label`, `self.plot_options` checkboxes
    (`log_q_check`, `log_i_check`, `error_check`, `legend_check`, `absolute_check`), `self.metadata_panel`
    (`H5MetadataPanel`, 4th tab "HDF5 Metadata"); left `list_panel` becomes a vertical QSplitter
    (`self.list_splitter`) with three titled sections "Live", "Files", "Processed"; action row
    Plot / Background / Clear Background / Average / Subtract & Keep / Export / Save Processed…
  - `selected_view_curves() -> list[ViewCurve]` (Live selection via `selected_indices` → `ensure_loaded` →
    `ViewCurve(origin="live", level=monitor, kind=kind_for_detector)`, then Files, then Processed);
    `set_background_from_selection()`, `clear_background()`, `average_selection()`, `subtract_and_keep()`,
    `export_selection()` (XAnoS .dat through viewer `_write_curve_export`; make its `record` argument optional),
    `plot_selected(*, switch_tab=True, user=False)` now draws Live + Files + Processed through `draw_curves`.
  - Follow Latest (`flush_display`): Live part replaced by the newest pair; current Files/Processed selections kept
    in the plot; selecting in Files/Processed does not toggle `following`; selecting in Live still pauses.
  - `files_panel.plan_files_opened` → `load_history(paths)`; `processed_opened` → `processed_panel.add`;
    `metadata_requested` → metadata tab.
- [ ] **Step 1: Failing tests** (use `_live_session`/`_run_plan` from `test_online_history` for live curves and the
  `_combined` analysis file): `test_background_from_files_applies_to_live_follow` (set Files solvent as background,
  feed a live curve with following on → plotted label contains " - 0.99 x "),
  `test_follow_keeps_files_overlay`, `test_selecting_files_does_not_pause_follow`, `test_average_live_rows_to_processed`
  (σ rule), `test_subtract_and_keep_records_inputs`, `test_mixed_levels_status_note`, `test_trim_still_runs`
  (after plotting old curves + a Files curve, `store.loaded_count()` ≤ plotted live count),
  `test_save_processed_reopens_in_files`.
- [ ] **Step 2–4:** FAIL → implement → PASS; run `tests/test_online_*.py` too.
- [ ] **Step 5: Commit** `viewer: Live/Files/Processed in one workspace with background, average, subtract`.

### Task 6: One window for both entry points; retire H5IqViewerDialog

**Files:**
- Modify: `src/aswaxs_live/tools/online_reducer/app.py`, `src/aswaxs_live/app/dashboard.py`,
  `src/aswaxs_live/tools/iq_viewer/viewer.py`, `src/aswaxs_live/tools/iq_viewer/__init__.py`,
  `src/aswaxs_live/tools/viewer/__init__.py`
- Delete tests: `test_iq_viewer_grouped_tree.py`, `test_iq_viewer_multi_file.py`, `test_iq_viewer_remove.py`
  (ported in Task 4); rewrite `test_iq_viewer_absolute_scale.py`, `test_iq_viewer_background_display.py`,
  the I-q part of `test_guided_window_layouts.py`, and the dialog parts of `test_asaxs_reference_curves.py`
  against the window.
- Test: `tests/test_viewer_window.py`

**Interfaces:**
- Produces: `MainWindow` title "FrameByFrame Viewer"; `MainWindow.open_files(paths: list[Path | str])`,
  `MainWindow.open_metadata_tab(path: Path | str | None)`; File menu gains "Open HDF5…", "Open Folder…",
  "Save Processed…"; `tools/viewer/__init__.py` exports `ViewerWindow = MainWindow` and
  `open_viewer(parent, files=None) -> MainWindow`. Dashboard: one attribute `self.viewer_window` used by
  `open_online_reducer`, `open_h5_iq_viewer`, `open_h5_iq_viewer_for_task` (opens `task.output_path`),
  `open_h5_structure_viewer`. `H5IqViewerDialog` class, pair table and its helpers are deleted from viewer.py
  (module-level helpers and `H5MetadataPanel` stay). `closeEvent` asks (Save / Discard / Cancel) when
  `processed_panel.unsaved`. Window layout saves `list_splitter` state.
- [ ] **Step 1: Failing tests** — `test_dashboard_both_actions_open_same_window`, `test_open_task_files`,
  `test_close_asks_when_unsaved` (patch `QMessageBox.question` to Cancel → event ignored), rewritten absolute-scale
  and background-display tests.
- [ ] **Step 2–4:** FAIL → implement → full suite PASS.
- [ ] **Step 5: Commit** `viewer: one window for Online Reducer and I-q Viewer; pair table retired`.

### Task 7: Raw detector frames

**Files:**
- Create: `src/aswaxs_live/tools/viewer/raw_frames.py`
- Modify: `files_panel.py`, `workspace.py`
- Test: `tests/test_viewer_raw_frames.py`

**Interfaces:**
- Produces:
  - `default_cache_dir() -> Path` (`%LOCALAPPDATA%/FrameByFrame/frames_1d_cache`);
  - `detector_for_raw(path, image_shape) -> str | None` (folder/name tokens Pil300K/SAXS, Eig1M/WAXS; else shape
    match against the configured mask shapes);
  - `monitor_for_raw(path, detector) -> str` (`"SPDS"` if a partner file with the same `pair_key` exists in the
    sibling detector folder, else `default_monitor_key("eig1m" if detector == "Eig1M" else "pil300k")`);
  - `class RawFrameReducer: __init__(cache_dir: Path, setups: dict[str, DetectorSetup]); calibration_problem(detector, image_shape) -> str | None;
    set_calibration(detector, poni, mask); reduce(path: Path) -> ViewCurve` — order: matching frames_1d row
    (`frame_curve_dir_for_raw(path)` file with same `source_name` + `source_size`) → cache hit (key: abspath, size,
    mtime_ns, `CalibrationFingerprint`) → integrate with `aswaxs_sequence` exactly as `engine.process_file`
    (read_frame_inputs, wavelength from energy, integrate_image_with_counting_error, divide by monitor) and write the
    row with `FrameCurveWriter` into the cache dir. Origin "raw", level monitor.
  - FilesPanel: raw files grouped under "Raw frames / <folder>" with SAXS/WAXS rows by `pair_key`; reduction runs in
    `QThreadPool`; rows show "not reduced"/"cached"; missing or wrong-size calibration asks once via
    `QFileDialog` (PONI then mask) and remembers in the reducer; Detector Images tab shows the selected raw frame
    through `workspace.update_detector_image`.
  - QC buttons also take selected raw rows: their reduced curves (same q grid per detector) are stacked into the
    frame series `FrameStabilityWidget.set_frame_series` takes (build it the way `OnlineCurveStore.frame_series` does).
- [ ] **Step 1: Failing tests** (PONI/mask/raw from `test_online_history` helpers, cache in tmp):
  `test_reduce_matches_engine` (same q/I as an engine-reduced curve of the same file),
  `test_second_reduce_hits_cache` (patch-free: count rows in the cache file stays 1),
  `test_uses_existing_frames_1d_row`, `test_wrong_size_mask_reports_problem`, `test_raw_file_opened_read_only`
  (file set read-only on disk; reduce still succeeds), `test_monitor_spds_when_partner_exists`.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Commit** `viewer: raw detector frames integrated with the online calibration, cached locally`.

### Task 8: Release 6.22.0

**Files:** `src/aswaxs_live/__init__.py`, `README.md`, memory note (outside repo).
- [ ] **Step 1:** Bump to 6.22.0; README section "FrameByFrame Viewer" (lists, background slots, average rule,
  raw cache location, pair table retired).
- [ ] **Step 2:** Full suite → all pass; real offscreen probe: open the window, open
  `scratchpad/er_redo/out/Er_2026_Jun_analysis.h5`, set solvent background, plot, screenshot for the user.
- [ ] **Step 3: Commit** `6.22.0: FrameByFrame Viewer (online live view + HDF5 I-q viewer in one window)`. No push.
