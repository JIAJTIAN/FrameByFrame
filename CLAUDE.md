# FrameByFrame

FrameByFrame (package `aswaxs_live`) is a PySide6 app for ASWAXS/ASAXS reduction at the ChemMatCARS beamline:
- a Dashboard with a Task Builder and a reduction queue;
- an online 1-D reducer and viewer that follow live Bluesky/ZMQ scans;
- the offline pipeline that writes `*_analysis.h5` and ASWAXS-format `.dat` files for XAnoS.

## Environment and commands

- Python: `C:/Users/jiajtian/AppData/Local/anaconda3/envs/pydm-env/python.exe` (pydm-env). This env has PySide6 and also PyQt5, which XAnoS and XModFit use in their own subprocesses. Install with `pip --no-deps` only.
- Full test suite, about 2 min: `QT_QPA_PLATFORM=offscreen <python> -m pytest -q -p no:warnings tests`. Redirect the output to a file and read the tail. While iterating, run single test files; run the full suite before saying something is done or committing.
- Set `PYTHONIOENCODING=utf-8` for scripts that print (the console is cp1252).
- Start the GUI: `run_gui.py`.

## Layout

- `src/aswaxs_live/app/`: the Dashboard (`dashboard.py`, large) and its panels.
- `src/aswaxs_live/reduction/`:
  - the pipeline: `aswaxs_sequence.py`, `stitching.py`, `live.py`;
  - the ASWAXS-format export: `xanos_export.py`;
  - the invariant, solvent-scale, monitor and GC steps.
- `src/aswaxs_live/workflows/`:
  - `task.py` (`TaskSpec`) and `queue.py`;
  - the analysis.h5 stage markers;
  - `plan_task.py` and `positions_csv.py` (finished plan → queue task).
- `src/aswaxs_live/tools/`:
  - `viewer/`: the FrameByFrame Viewer (Live, Files, Processed);
  - `online_reducer/`: the ZMQ receiver, engine and workspace;
  - `iq_viewer/`: HDF5 curve discovery and the metadata panel;
  - `pyfai_setup/`, `rack_builder/`, and `linkers/` (XAnoS and XModFit hosts).
- `docs/superpowers/specs/` and `plans/`: approved designs, named `YYYY-MM-DD-<topic>-design.md`.

## Hard rules (from the user, verbatim)

- "Do not modify ASWAXS_reduction_pipeline_v5"
- "Do not push or merge anything unless explicitly requested". Commit only when asked as well; each request covers that one action.
- "Inspect git status and git diff before editing"
- "Preserve all existing uncommitted changes". Never `git checkout`, `restore` or `stash` work you didn't make.
- "Never import PyQt5 and PySide6 into the same process"
- "Raw detector HDF5 files must always be opened read-only"
- "Never publish messages to the production Kafka topic or production ZMQ endpoints". In tests, drive the receiver and engine signals directly.
- "Do not commit, push, or modify the external beamline server". Never upload or `scp` plan files (`ASWAXS_Plans.py` etc.): the user uploads them. Never edit EasyBluesky.
- User data on `Y:`, `Z:`, `E:` and Box is read-only. Probes write to a scratch folder.

## Conventions

- **Main branch only, no feature branches.** Every shipped change bumps `__version__` in `src/aswaxs_live/__init__.py`; `pyproject.toml` reads it. Bump the minor version per feature (6.27.0 → 6.28.0).
- **Commit messages:** `6.x.0: <what changed>`, one commit per version, no attribution lines.
- **Every feature gets a README section headed with its version.** Write equations in LaTeX (`$...$`, `$$...$$`).
- **Test first, then implement.** For Qt behaviour, use real offscreen probes (real dashboard or viewer widgets, real files), not mocks. The offscreen platform has no fonts, so screenshots show no text.
- **analysis.h5 stage markers:**
  - A run continues from the file and never redoes a finished stage automatically.
  - If settings changed, it keeps the file and warns.
  - Only "Redo Analysis" rebuilds.
  - Each stage records `software_version` and `finished_at`.
- **Names:**
  - The text format is called "ASWAXS format": folder `ASWAXS format/` and `aswaxs_file_list.txt`. Readers also accept the old `XAnos format/`.
  - "XAnoS Components" is the external program and keeps its name.
  - HDF5 names such as `xanos_calibration_factor` stay, so existing files still read.
- **Absolute scale:** exported `.dat` files hold unscaled I with `CF=` and `Thickness=` in the header, so XAnoS applies them once.
- **Sample roles come only from what the user wrote** (a CSV `role` column or the Rack Builder). Never guess them from names.
- **Ask the user about the experiment** (what was measured, sample conditions) instead of searching logs for it.
- **UI text** names things the way the user sees them (sample names, conditions), not internal codes.

## Real test data (read-only)

- `Y:\ASWAXS\nyu_jin_montclare\ESAF-305522_2026-12-18\WR_BCP`:
  - EasyBluesky's `plans_log.jsonl`, written when each plan ends;
  - the positions CSVs, in the experiment folder;
  - raw scan 39, `FC_ASWAXS_Zn_1wtNP_100Pep_500Tb_500Zn`: 30 energies × 5 positions × 10 frames, Pil300K + Eig1M;
  - its 6.25.0 result under `Extracted\`.
