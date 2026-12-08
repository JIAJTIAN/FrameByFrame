# analysis.h5 Stage Markers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stage groups in analysis.h5 record done/inputs/versions; a queue run continues from existing files, keeps finished stages, warns on settings differences, and only "Redo Analysis" rebuilds from raw.

**Architecture:** A new pure module `reduction/stage_markers.py` owns input records, markers, file/stage state and difference messages. Writers mark stages (`aswaxs_sequence` for reduction, the queue for stitching and corrections). `workflows/queue.run_task` gains a continue/redo decision per stage and returns warnings; the dashboard adds a Redo Analysis action and shows warnings.

**Tech Stack:** Python 3, h5py, PySide6 (dashboard), pytest.

**Spec:** `docs/superpowers/specs/2026-12-08-analysis-h5-stage-markers-design.md`

## Global Constraints

- Raw detector HDF5 files are opened read-only, always.
- PySide6 only in first-party GUI processes; no PyQt5 import.
- Do not modify `ASWAXS_reduction_pipeline_v5`.
- Tests: `QT_QPA_PLATFORM=offscreen /c/Users/jiajtian/AppData/Local/anaconda3/envs/pydm-env/python.exe -m pytest tests -q` (run from the repo root). Baseline: 164 passed.
- Never write into original data on Y: or E:; probes write output to the session scratchpad.
- Commit to `main`; do not push unless the user asks.
- A finished stage is never redone automatically; only `run_task(..., redo=True)` deletes outputs.

## Review Focus

1. **Older file that gets a new stage added** (e.g. old combined file with stitching but no corrections): the old unmarked stages must stay "done, inputs unknown" after the new stage is marked. They must not turn into "unfinished" and get deleted on the next run. Test in Task 1 (`test_marking_a_stage_in_an_older_file_keeps_it_older`).
2. **Corrupted / unreadable analysis file** (crash mid-write): treat it as not done and rebuild that file. Never raise out of `run_task`. Test in Task 4 (`test_unreadable_detector_file_is_rebuilt`).
3. **Folder-mode tasks** (no selected files): the queue's raw-file list must match what the reducer used, or every run warns falsely. Test in Task 4 (`test_folder_mode_record_matches_first_n_sorted_files`).
4. **Run Task on a completed task** used to restart from scratch and now continues. The user must still have a one-click way to rebuild, with a confirmation because it deletes files. Test in Task 5 (`test_redo_analysis_asks_before_deleting`).
5. **SAXS-only and one-detector tasks** have no stitching and/or no corrections stage. Continue mode must not demand a missing stage or crash. Test in Task 4 (`test_saxs_only_single_detector_second_run_writes_nothing`).

---

### Task 1: `stage_markers` module

**Files:**
- Create: `src/aswaxs_live/reduction/stage_markers.py`
- Modify: `src/aswaxs_live/reduction/analysis_h5.py` (rename `_latest_versioned_name` → public `latest_versioned_name`, keep the old name as an alias)
- Test: `tests/test_stage_markers.py`

**Interfaces:**
- Consumes: `analysis_h5.file_sha256(path) -> str`, `analysis_h5.latest_versioned_name(parent: h5py.Group, base_name: str) -> str | None`
- Produces (all in `aswaxs_live.reduction.stage_markers`):
  - `ANALYSIS_FORMAT_VERSION = 1`; `STAGE_METHOD_VERSIONS = {"reduction": 1, "stitching": 1, "corrections": 1}`
  - `REDUCTION_GROUP = "entry/process_01_reduction"`, `STITCHING_GROUP = "entry/stitched_averages"`, `BACKGROUND_GROUP = "entry/process_02_background_subtraction"`, `GC_GROUP = "entry/process_03_glassy_carbon_normalization"`, `ASAXS_OUTPUTS_GROUP = "entry/asaxs_outputs"`, `HISTORY_DATASET = "entry/history"`
  - `class FileState(Enum)`: `MISSING, UNREADABLE, OLDER, CURRENT, NEWER`
  - `class StageState(Enum)`: `NOT_DONE, DONE, DONE_UNKNOWN_INPUTS`
  - `software_version() -> str` (`importlib.metadata.version("framebyframe-aswaxs")`, `"unknown"` on failure)
  - `record_sha256(record: Mapping) -> str` (sha256 of `json.dumps(record, sort_keys=True, separators=(",", ":"))`)
  - `raw_file_identity(paths: Sequence[Path]) -> list[list]`: each `[path.parent.parent.name, path.name, size_bytes]`, in the given order
  - `reduction_input_record(*, raw_files: Sequence[Path], dataset_path: str, poni: str | Path, mask: str | Path, npt: int, unit: str, monitor_key: str, num_energies: int, num_groups: int, num_frames: int, outlier_zmax: float, delta_energy_percent: float) -> dict`
  - `stitching_input_record(*, pil300k_reduction: Mapping | None, eig1m_reduction: Mapping | None, overlap_q_max: float) -> dict`
  - `corrections_input_record(*, upstream_stage: str, upstream_record: Mapping | None, air_group: int | None, empty_group: int | None, gc_group: int | None, capillary_thickness: float, gc_thickness: float, gc_q_range: Sequence[float], gc_reference: str, asaxs_pairs: Sequence[str], subtract_fluorescence: bool) -> dict`
  - `analysis_file_state(path: Path) -> FileState`
  - `stage_state(path: Path, group_path: str) -> StageState`
  - `read_input_record(path: Path, group_path: str) -> dict | None`
  - `mark_stage_done(path: Path, group_path: str, stage: str, input_record: Mapping) -> None`
  - `record_differences(stage: str, stored: Mapping, current: Mapping) -> list[str]`

Record contents (the `"stage"` key is always present):
- reduction: `stage, method_version, raw_files (raw_file_identity), dataset_path, poni_sha256, mask_sha256, npt, unit, monitor_key, num_energies, num_groups, num_frames, outlier_zmax, delta_energy_percent`
- stitching: `stage, method_version, Pil300K_reduction_sha256, Eig1M_reduction_sha256, overlap_q_max` (sha of `None` upstream → `None`)
- corrections: `stage, method_version, upstream_stage, upstream_sha256, air_group, empty_group, gc_group, capillary_thickness, gc_thickness, gc_q_range (list), gc_reference, asaxs_pairs (list), subtract_fluorescence`

Rules the tests pin:
- `analysis_file_state`: no file → MISSING; `h5py.File` raises → UNREADABLE; root attr `analysis_format_version` missing → OLDER; equal to 1 → CURRENT; greater → NEWER.
- `stage_state`: the group is resolved with `latest_versioned_name` on its parent (so old `_v002` names count). Attr `stage_status == "done"` → DONE. Group present without the marker → DONE_UNKNOWN_INPUTS in an OLDER file, NOT_DONE in a CURRENT file. Group absent, file missing or unreadable → NOT_DONE.
- `mark_stage_done` writes these group attrs: `stage_status="done"`, `stage_name`, `stage_method_version`, `software_version`, `input_record` (canonical JSON), `finished_at` (UTC ISO). `stage_status` is written **last**. It appends `"{finished_at} | {stage} | done | {software_version}"` to the resizable utf-8 string dataset `entry/history`. Format-version algorithm:

```python
if "analysis_format_version" not in root.attrs:
    unmarked = [g for g in stage groups in /entry (names starting "process_", "stitched_averages", "asaxs_outputs")
                if g is not the group being marked and g.attrs.get("stage_status") != "done"]
    if not unmarked:
        root.attrs["analysis_format_version"] = ANALYSIS_FORMAT_VERSION
```

- `record_differences` compares the union of keys except `"stage"`. Missing keys count as `None`. Scalars produce `"{stage}: file used {key} {old}, task says {new}; redo analysis to apply"`. The key `raw_files` produces `"{stage}: file used {n_old} raw files, task has {n_new} ({k} differ); redo analysis to apply"`, where `k` counts positions that differ plus the length difference. Equal records → `[]`.

- [ ] **Step 1: Write the failing tests** in `tests/test_stage_markers.py`:
  - `test_file_state_missing_unreadable_older_current_newer`: write a file with junk bytes → UNREADABLE; `h5py` file without the attr → OLDER; attr 1 → CURRENT; attr 2 → NEWER; nonexistent → MISSING.
  - `test_mark_stage_done_writes_marker_history_and_format_version`: new file with only `entry/process_01_reduction/data/q`. After `mark_stage_done(..., REDUCTION_GROUP, "reduction", rec)`: `stage_state == DONE`, `read_input_record == rec`, `root.attrs["analysis_format_version"] == 1`, `entry/history` has 1 line ending `"| reduction | done | " + software_version()`.
  - `test_group_without_marker_is_not_done_in_current_file`: CURRENT file + unmarked `entry/stitched_averages` → NOT_DONE.
  - `test_older_file_stages_are_done_with_unknown_inputs`: file with `entry/process_01_reduction_v002` and no attr → `stage_state(..., REDUCTION_GROUP) == DONE_UNKNOWN_INPUTS`.
  - `test_marking_a_stage_in_an_older_file_keeps_it_older`: older file with unmarked `process_01_reduction`; mark `entry/process_02_background_subtraction` → file still OLDER, reduction still DONE_UNKNOWN_INPUTS, background DONE.
  - `test_reduction_record_uses_folder_name_file_name_and_size`: two temp files `<tmp>/ExpA/Pil300K/a.h5` (3 bytes), `.../b.h5` (5 bytes) → `record["raw_files"] == [["ExpA","a.h5",3],["ExpA","b.h5",5]]`; `poni_sha256 == file_sha256(poni)`.
  - `test_record_differences_messages`: corrections records differing only in `empty_group` 3→4 → `["corrections: file used empty_group 3, task says 4; redo analysis to apply"]`; reduction records with 3 vs 4 raw files, one renamed → `["reduction: file used 3 raw files, task has 4 (2 differ); redo analysis to apply"]`; equal → `[]`.
  - `test_record_sha256_ignores_key_order`.
- [ ] **Step 2: Run, expect FAIL** (`ModuleNotFoundError: aswaxs_live.reduction.stage_markers`): `... -m pytest tests/test_stage_markers.py -q`
- [ ] **Step 3: Implement** `stage_markers.py` per the interfaces and rules above; add `latest_versioned_name` to `analysis_h5.py`.
- [ ] **Step 4: Run, expect PASS**, then the full suite: 164 + 8 passed.
- [ ] **Step 5: Commit** `feat(analysis-h5): stage marker records and file/stage state`

---

### Task 2: One group per stage; new files get the format version

**Files:**
- Modify: `src/aswaxs_live/reduction/analysis_h5.py` (`write_process_group` ~line 132, `create_analysis_h5_from_data` ~line 87, `_add_process_summary`)
- Test: `tests/test_stage_markers.py` (append)

**Interfaces:**
- Consumes: `stage_markers.ANALYSIS_FORMAT_VERSION`, `latest_versioned_name`
- Produces: `write_process_group(...)` keeps its signature and return value (`"/entry/<base_name>"`), but now **replaces** an existing `<base_name>` group (and deletes any `<base_name>_vNNN` siblings) instead of creating `_v002`. `create_analysis_h5_from_data` sets root attr `analysis_format_version = 1` only when it creates the file (mode `"w"`).

- [ ] **Step 1: Write the failing tests:**
  - `test_rewriting_a_stage_replaces_the_group`: call `write_process_group` twice for stage `"background_subtraction"` → `entry` contains `process_02_background_subtraction` and no `_v002`.
  - `test_new_analysis_file_is_current_format`: `create_analysis_h5_from_data([raw], out)` on a synthetic raw file (opened read-only) → `analysis_file_state(out) == CURRENT`.
  - `test_existing_older_file_is_not_upgraded_by_data_reference_refresh`: an existing file without the attr, refreshed with `create_analysis_h5_from_data(..., overwrite=False)` → still OLDER.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, expect PASS** (full suite green).
- [ ] **Step 5: Commit** `feat(analysis-h5): one group per stage, format version on new files`

---

### Task 3: Reducer marks reduction done

**Files:**
- Modify: `src/aswaxs_live/reduction/aswaxs_sequence.py` (`_write_sequence_analysis_h5` ~line 1583: call the new helper right after `write_frame_stability_results(...)`, before the `if not final_outputs: return`)
- Test: `tests/test_stage_markers.py` (append)

**Interfaces:**
- Consumes: `stage_markers.reduction_input_record`, `mark_stage_done`, `REDUCTION_GROUP`
- Produces: `aswaxs_sequence.reduction_record_from_args(items: list[ManifestItem], args: argparse.Namespace, monitor_key: str) -> dict`, which builds the record from `[item.path for item in items]` (manifest order), `args.dataset_path, args.poni, args.mask, args.npt, args.unit, monitor_key, args.num_energies, args.num_groups, args.num_frames, args.outlier_zmax, args.delta_energy_percent`. Also `_mark_reduction_done(analysis_path: Path, items, args, monitor_key) -> None`.

- [ ] **Step 1: Write the failing test** `test_reducer_record_matches_queue_inputs`: build `args = build_parser().parse_args([...minimal required args with --manifest <tmp csv> --poni <tmp> --mask <tmp> --num-energies 1 --num-groups 1 --num-frames 2...])` and two `ManifestItem`s on temp files. `reduction_record_from_args(items, args, "SPDS")` must equal `reduction_input_record(...)` built from the same values with `outlier_zmax=3.5` and `delta_energy_percent=build_parser().get_default("delta_energy_percent")`.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement**; the call site writes the marker after all reduction datasets and frame-stability results.
- [ ] **Step 4: Run, expect PASS** (full suite).
- [ ] **Step 5: Commit** `feat(reduction): mark reduction stage done with its input record`

---

### Task 4: Queue continues from files, warns, redoes only on request

**Files:**
- Modify: `src/aswaxs_live/workflows/queue.py` (`run_task` ~line 241, `_finish_saxs_only_task`, `_write_single_detector_asaxs_outputs`)
- Test: `tests/test_queue_continue.py` (new)

**Interfaces:**
- Consumes: everything from Task 1; `aswaxs_sequence.build_parser().get_default(...)` for `outlier_zmax` and `delta_energy_percent`; `stitching.DEFAULT_OVERLAP_Q_MAX`
- Produces:
  - `run_task(task, log, should_stop=None, progress=None, *, redo: bool = False) -> list[str]`, which returns the warnings (empty on a clean run). `redo=True` calls `_prepare_restart_outputs` first (today's behaviour); `redo=False` never calls it.
  - `detector_raw_files(task: TaskSpec, detector: str) -> list[Path]`: selected files (sorted) if any, else `sort_h5_files(task.detector_dir(detector).glob(task.pattern))[: task.expected_files_per_detector]`
  - `detector_reduction_record(task: TaskSpec, detector: str) -> dict`
  - `task_corrections_record(task: TaskSpec, upstream_stage: str, upstream_record: Mapping | None) -> dict` (`gc_q_range=(0.03, 0.20)`, `gc_reference="NIST_SRM3600_builtin"`, `subtract_fluorescence=False`, `asaxs_pairs=[p.cli_value() for p in task.asaxs_pairs]`, matching the values `run_task` passes today)

Decision rules for `redo=False`, in order:

| Step | Condition | Action |
|---|---|---|
| reduction, per active detector | file NEWER | skip the detector, warn `"{detector} analysis file was written by newer FrameByFrame; redo analysis or update the software"`, and skip every later stage of the task (no combined writes) |
| | stage DONE or DONE_UNKNOWN_INPUTS | skip the subprocess for that detector; if DONE, add `record_differences("reduction", stored, detector_reduction_record(task, d))` to the warnings |
| | otherwise (NOT_DONE, MISSING, UNREADABLE) | `_clear_detector_output_records(task, d)` then run the reducer for that detector only |
| stitching (two detectors) | combined NEWER | skip all combined stages, warn as above with "combined" |
| | stage DONE / DONE_UNKNOWN_INPUTS | keep; if DONE and a detector's reduction was rerun this run, or its stored upstream sha differs, warn via `record_differences("stitching", ...)` |
| | otherwise | delete the combined file (if any), run `update_live_stitched_averages`, then `mark_stage_done(combined, STITCHING_GROUP, "stitching", stitching_input_record(...))` using the detectors' stored reduction records |
| one-detector copy | combined has REDUCTION_GROUP DONE / DONE_UNKNOWN_INPUTS | keep |
| | otherwise | copy the detector file to combined (as today) |
| corrections (ASAXS) | every required group DONE / DONE_UNKNOWN_INPUTS (`BACKGROUND_GROUP`, `ASAXS_OUTPUTS_GROUP`, plus `GC_GROUP` when `task.gc_group is not None`) | keep; if DONE, warn via `record_differences("corrections", stored_from_BACKGROUND_GROUP, task_corrections_record(...))` |
| | otherwise | run corrections as today, then `mark_stage_done` on each required group with the same record |
| XAnoS export | corrections were written this run, or `<output>/XAnos format` has no `.dat` | run the export (inside the corrections writer when corrections run; otherwise call `export_analysis_h5_to_xanos_format` directly with today's arguments for the mode) |

Every warning is also `log(f"{task.task_name}: warning: {text}")`. Older combined/detector files add one warning, `"older analysis file: stages kept, inputs not recorded"`, once per file.

- [ ] **Step 1: Write the failing tests** in `tests/test_queue_continue.py`. Stub `aswaxs_live.workflows.queue._run_detector_reducers_parallel` with a fake that records which detectors it ran. For each, the fake writes a detector analysis file with `write_reduction_to_analysis_h5`: 2 rows, Pil300K q 0.005–0.3, Eig1M q 0.2–3.0, 200 points, smooth I. It then calls `mark_stage_done(..., detector_reduction_record(task, d))`. Stub `queue.write_stitched_asaxs_outputs` and `queue.export_analysis_h5_to_xanos_format` to write minimal groups / one `.dat` and count calls. Real `update_live_stitched_averages`. Raw files: small synthetic h5 files under `tmp/Exp/Pil300K` and `tmp/Exp/Eig1M`.
  - `test_second_run_skips_everything_and_returns_no_warnings`: run 1 runs both detectors, stitching, corrections. Run 2: reducer not called, stitching file unchanged (mtime), corrections stub not called, returns `[]`.
  - `test_changed_empty_group_keeps_corrections_and_warns`: after run 1 set `task.empty_group = 4`; run 2 returns exactly `["corrections: file used empty_group 3, task says 4; redo analysis to apply"]`; corrections stub not called.
  - `test_unfinished_reduction_is_rerun`: remove `stage_status` from Pil300K's reduction group → run 2 reruns Pil300K only; stitching kept; warnings mention stitching.
  - `test_unreadable_detector_file_is_rebuilt`: overwrite the Eig1M analysis file with junk bytes → run 2 reruns Eig1M, no exception.
  - `test_older_files_are_kept_with_one_note`: strip `analysis_format_version` and all markers from all files → run 2 runs nothing; warnings contain `"older analysis file: stages kept, inputs not recorded"`.
  - `test_newer_file_is_left_untouched`: set the combined attr to 2 → run 2 returns a warning containing "newer FrameByFrame", and the combined file bytes are unchanged.
  - `test_redo_deletes_and_runs_everything`: `run_task(task, log, redo=True)` after run 1 → both detectors, stitching and corrections run again.
  - `test_folder_mode_record_matches_first_n_sorted_files`: task with no selected files and 3 extra files in the folder → `detector_raw_files` returns the first `expected_files_per_detector` sorted files.
  - `test_saxs_only_single_detector_second_run_writes_nothing`: SAXS-only, Pil300K only → run 2: reducer not called, no copy (combined mtime unchanged), export not called (`.dat` exists), `[]`.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** per the table. `_run_detector_reducers_parallel` gets a `detectors: Sequence[str]` parameter so only the needed detectors run; update its call and progress bookkeeping accordingly.
- [ ] **Step 4: Run, expect PASS**, plus the full suite. Existing restart tests in `tests/test_xanos_restart_cleanup.py` must still pass.
- [ ] **Step 5: Commit** `feat(queue): continue from analysis files, warn on differences, redo on request`

---

### Task 5: Dashboard: Redo Analysis and warnings

**Files:**
- Modify: `src/aswaxs_live/app/dashboard.py` (`TaskRunner` ~line 358, actions ~line 1078, `run_selected`/`_start_runner` ~line 3331, `_task_started`, `_task_finished` ~line 3463)
- Test: `tests/test_queue_continue.py` (append, offscreen)

**Interfaces:**
- Consumes: `run_task(..., redo=...) -> list[str]`
- Produces:
  - `TaskRunner(tasks, indices, accepted_indices, *, run_any_status=False, redo=False)`. It passes `redo` to `run_task`. On success it emits `task_finished(index, True, message, ...)`, with message `"Complete"` when there are no warnings, else `f"Complete with {n} warning(s)"`.
  - `self.redo_selected_action = QtGui.QAction("Redo Analysis", self)`, placed next to "Run Task" wherever that action is added. It calls `redo_selected()`.
  - `_confirm_redo(task_names: list[str]) -> bool`: a `QMessageBox.question` with the text `"Redo analysis deletes the analysis files of {names} and reduces again from raw. Continue?"`.
  - `_start_runner(indices, *, skip_invalid, run_any_status, redo=False)`. `_task_started` sets the message to `"Restarting from scratch"` when redoing, else `"Continuing from analysis files"`.
  - Status stays `"Done"` with warnings, so the XAnoS gate keeps working; the message carries the count.

- [ ] **Step 1: Write the failing tests:**
  - `test_runner_passes_redo_and_reports_warning_count`: monkeypatch `dashboard.run_task` to capture kwargs and return `["a", "b"]`, and stub `record_task_run_timing`. Call `TaskRunner(..., redo=True).run()` synchronously → captured `redo is True`; finished message `"Complete with 2 warning(s)"`.
  - `test_redo_analysis_asks_before_deleting`: build the main window offscreen with one task, select it, and monkeypatch `_confirm_redo` → False and `_start_runner` to record calls. `redo_selected()` → no call. With → True → one call with `redo=True`.
  - `test_run_task_action_continues`: `run_selected()` → `_start_runner` called with `redo=False`.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, expect PASS**, plus the full suite.
- [ ] **Step 5: Commit** `feat(dashboard): Redo Analysis action, continue by default, warning count`

---

### Task 6: Real end-to-end check, docs, version

**Files:**
- Modify: `pyproject.toml` (`version = "6.2.0"`), `docs/architecture.md` (one short section, "Stage markers in analysis.h5", that links the spec)
- Probe script: session scratchpad only (not committed)

- [ ] **Step 1: Real probe on sim data**, read-only raw from `Y:\ASWAXS\Jiajun\UVVis_Test_1124\Sim_Test\{Pil300K_Sim,Eig1M_Sim}` (scan 167, 110 files each), output dir in the scratchpad. Use `run_task` with the PONI and mask from `online_reducer_settings.json`, SAXS-only, both detectors, `num_energies=1, num_groups=1, num_frames=110`, with selected files. Point `pil300k_files`/`eig1m_files` at the sim files, since the folder names end in `_Sim`.
  Expected:
  - run 1 writes both detector files and the combined file, each `CURRENT` with markers and `entry/history`;
  - run 2 returns `[]`, starts no reducer subprocess and takes seconds;
  - after changing `npt` to 999, run 3 keeps everything and returns one reduction warning per detector, `"reduction: file used npt 1000, task says 999; redo analysis to apply"`;
  - `redo=True` rebuilds.
  Report wall times for runs 1 and 2.
- [ ] **Step 2: Older-file probe:** copy an existing pre-change analysis.h5 if one is on local disk (otherwise strip the attrs from run 1's copy) and run 2 against it → kept, one "older analysis file" note.
- [ ] **Step 3: Bump the version and update the docs**; full suite green.
- [ ] **Step 4: Commit** `chore: stage markers docs, bump version to 6.2.0`
