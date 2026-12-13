# FrameByFrame

**FrameByFrame** is a GUI-driven data reduction platform for synchrotron SAXS, WAXS, and ASAXS experiments. It turns raw detector frames into analysis-ready I(q) curves through a guided five-step wizard, then links directly to XAnoS for anomalous scattering decomposition and XModFit for model fitting.

---

## Installation

Clone the repository and install into your conda environment with an editable install:

```bash
pip install -e .
```

Then launch the application with:

```bash
FrameByFrame
```

Wizard settings are persisted automatically between sessions.

---

## End-to-End Workflow

```mermaid
flowchart TD
    A["Raw HDF5 Frames\n(Pil300K · Eig1M)"] --> W

    subgraph W["5-Step Task Builder"]
        direction TB
        S1["Step 1 · Task Type & Detectors"]
        S2["Step 2 · Sequence (file count)"]
        S3["Step 3 · Raw Data & Output"]
        S4["Step 4 · Calibration & Monitor"]
        S5["Step 5 · Samples & Finish"]
        S1 --> S2 --> S3 --> S4 --> S5
    end

    W --> Q["Task Queue\n(run · pause · reorder)"]
    Q --> R["Multicore Reduction\npyFAI azimuthal integration\nmonitor normalization"]

    R --> mode{Reduction Mode}

    mode -- "SAXS only" --> H5S["Analysis HDF5\nI(q) curves + QC"]
    mode -- "ASAXS" --> H5A["Analysis HDF5\n+ XAnoS .dat exports"]

    H5A --> XA["XAnoS Components\nAnomalous decomposition"]
    XA --> XM["XModFit\nModel fitting"]

    H5S --> V["HDF5 I-q Viewer\nFrame overlays · QC reports · Heatmaps"]
    H5A --> V
```

---

## 5-Step Task Builder

Click **New Task** on the dashboard to open the task builder. Navigate with **Back** and **Next**; click **Add to Queue** on the last step to submit. A new task keeps the PONI/mask files and the last sample names (ASAXS pairs, SAXS group names), ready to edit; with nothing remembered the pair table starts with one empty row.

The steps follow what each one needs: the task type sets the detectors and whether there are several energies, the sequence sets how many files the task needs, and the raw data is then checked against that count (6.10.0; before, the raw data came first).

### Step 1 — Task Type

Select the card that matches your experiment:

| Mode | When to use |
|------|-------------|
| **ASAXS / XAnoS** | Anomalous SAXS: data collected at 3+ energies near an element's absorption edge. FrameByFrame reduces all energies and exports XAnoS-format `.dat` files for component extraction. Next to each sample, the solvent − empty, empty and air curves are saved in `XAnos format/<name>/solvent`, `/empty` and `/air` (`energy_001_<name>_solvent.dat`, ...), with the sample's CF, thickness and energy in their headers, so they are calibrated exactly like the sample. No solvent curve is written when a pair's solvent group is the Empty or Air group (a solid sample's background). |
| **SAXS Only** | Single-energy SAXS or WAXS. Standard azimuthal integration with background subtraction and optional absolute scaling. Each group can be named with its sample on the Samples page; the name is added to that group's XAnoS file (`<name>_005_<sample>_final.dat`). |

**Detector Mode** controls which detector pipelines run: Pil300K only (SAXS), Eig1M only (WAXS), or both simultaneously.

A **Task Name** field names the queue entry. Left empty, it is filled with the raw data folder's name when you leave the Raw Data step.

---

### Step 2 — Sequence

Set the acquisition geometry using the **Energies**, **Groups**, and **Frames** spinboxes (SAXS only: one energy, not asked). A live summary below them shows the number of frame files the task needs, per detector and in total for the detector mode.

---

### Step 3 — Raw Data

The step opens with the file count the sequence needs. Browse to or paste an experiment folder path; the app scans it and reports, per detector, how many `.h5` frame files it found and whether that matches the sequence (green), or how many are missing or extra (orange). A folder holding an exact multiple of the sequence (repeated runs) also passes. Individual HDF5 files can be selected instead when the folder convention does not apply; a selection must match the count exactly.

**Output folder** is derived automatically from the raw data location. Override it only when saving results elsewhere.

---

### Step 4 — Calibration

Set a **PONI file** and **Mask file** for each active detector. The PONI file encodes beam center, sample-detector distance, and detector tilt; the mask excludes dead pixels, beamstop shadow, and module gaps.

**Monitor normalization PV** — choose the beamline intensity monitor channel for flux normalization. The PV names are read from the raw files when the step opens; *Scan PVs from HDF5* reads them again.

**Common settings** — sample and glassy-carbon capillary thickness (used for transmission correction and absolute calibration), and the CPU core budget for parallel reduction.

---

### Step 5 — Samples & Finish

Assign sequence group numbers to their physical roles (GC, Air, Empty). Then define **sample / solvent pairs**: each row names one output file and maps a sample group to its solvent background group.

**Visual Rack Builder** — opens a graphical capillary rack layout where you drag and assign roles to physical positions. Assignments feed back into the pair table automatically.

Click **Add to Queue** to submit the task.

---

## Commands and Shortcuts

Each command has one home (6.11.1):

- **Menu bar** — application-level only. **File** (the queue file): New Queue (Ctrl+Shift+N), Open Queue… (Ctrl+O), Save Queue (Ctrl+S), Save Queue As… (Ctrl+Shift+S), Recover Completed Results…, Clear Queue, Exit (Ctrl+Q). **Analysis**: Review Frame Outliers…, Send to XAnoS Components, HDF5 I-q Plot Viewer (Ctrl+I), HDF5 Metadata, Open Output Folder. **Tools**: pyFAI PONI / Mask Setup, Online 1-D Reducer, Sample Position / Pair Planner, XAnoS Components, XModFit, Settings…. **Help**.
- **Toolbar** — the everyday commands in workflow order: New Task (Ctrl+N), Edit Task | Start Queue (F5), Stop (Shift+F5), Redo Analysis | I-q Viewer, Frame Outliers, Output Folder. Stop is active only while the queue runs.
- **Queue right-click menu** — everything about the selected task(s): Edit Task (Ctrl+E), Run Task (Ctrl+F5), Redo Analysis, Review Frame Outliers, Send to XAnoS, Open Output Folder, Copy / Paste / Duplicate (Ctrl+C / Ctrl+V / Ctrl+D), Move Up / Down (Ctrl+↑ / Ctrl+↓), Set Status…, Delete Task (Del, last).
- **Tabs** — Task Builder (Ctrl+1) and Dashboard (Ctrl+2).

All shortcuts work anywhere in the window. Destructive commands (Clear Queue, Delete Task) are never on the toolbar, away from Start/Stop.

## Task Queue

Tasks appear as rows showing name, status, detector configuration, sequence geometry, and number of pairs. They can be added, edited, reordered, and removed while the queue is running.

Progress shows per-detector frame counts (Pil300K and Eig1M independently) and a smoothed ETA. Reduction runs multicore — one process pool job per (energy, group) pair, so 15 energies × 6 groups schedules 90 parallel jobs per detector.

When a task completes, a **Reduction Complete** dialog offers to open the result directly in **XAnoS Components** (ASAXS tasks only).

---

## Frame Outlier Filtering

Bad frames are found in two steps, both per detector group (groups are never compared with each other):

1. **Across energies (6.9.0).** Below an absorption edge, f′(E) changes monotonically towards the edge and f″(E) stays nearly constant, so each group's intensity changes smoothly and monotonically between adjacent energies (Stuhrmann 1985; Ballauff & Jusufi 2006, *Colloid Polym. Sci.* 284:1303; Sztucki et al. 2012). Groups without the resonant element (GC, air, empty cell, solvent) change only through absorption and detector/monitor efficiency, which are smooth too.
   - **Populations.** Within each energy the frames are split into populations: frames that agree within their frame-to-frame noise, in three q bands. The noise is taken from the quietest runs of consecutive frames, so a wandering majority cannot hide a steady minority.
   - **Trend test.** Each energy must lie between its neighbouring energies, within 10 % (`--energy-trend-tolerance`; 0 turns the check off). It is also compared with the brackets that skip one neighbour, so two adjacent bad energies cannot vouch for each other. The first and last energies are compared with a straight continuation, at twice the tolerance. Air and the empty cell may have a real shallow minimum, and points at the edge may fall steeply; neither counts as an outlier.
   - **Majority off trend.** By default an energy uses all its frames, exactly as before. If that is off the trend but a population of frames is on it, the population is used (*majority off trend, minority used*). This works whether the bad frames form one block or wander, as in Mo132_Yb on 2026-12-12: at 8.6994 keV, sample frames 1–8 were steady and frames 9–20 wandered 0.8–1.3×; the 8 steady frames are used (7 kept).
   - **Nothing fits.** If no population fits the trend, the energy is flagged and its frames are kept.
2. **Within an energy.** The MAD modified-z filter on total intensity (`--outlier-zmax`, default 3.5) runs as before. When an energy switched population, the filter is centred on the chosen population.

On the 2026-12 data, the trend check changed only three energies:
- FC Empty at 11.8564 keV: off its neighbours' trend in all 100 frames (×61 at mid q on Pil300K); flagged.
- Mo132_Yb sample at 8.4440 keV: every frame wanders, 65% above the trend; flagged.
- Mo132_Yb sample at 8.6994 keV: the steady minority is used.

Five other Mo132 tasks were unchanged.

**Review Frame Outliers…** (Analysis menu, the **Frame Outliers** toolbar button, or the queue right-click menu):
- One panel per group shows every frame's ∫ I dq (monitor normalized) against energy: kept frames, rejected frames (red ×), the mean of kept frames, and the listed energies (orange band).
- The table lists energies the trend check flagged, or where the frames split into populations. Selecting a row colours that energy's populations and plots each population's mean I(q) next to the neighbouring energies' averages.
- In **Use**, pick *Automatic (trend)*, a population (1 = largest), or *All frames (plain filter)*. **Save Choices** stores them in the task; **Redo Analysis** applies them (`--population-choice GROUP:ENERGY=POP`), and the within-energy filter then runs around your choice.
- Files reduced before 6.9.0 are checked in the window for display only; Redo Analysis applies the check.
- Flagged energies also appear in the task's warnings.

The results are stored in `/entry/process_01_reduction/energy_trend_qc` (status, populations, excess per q band, tolerance). `frame_filter_log` gains each frame's `frame_total_intensity` and `population`. Rejection reasons are `total_intensity_outlier`, `energy_trend_off_trend_population` or `human_choice_other_population`.

---

## Live I(q) Preview

The right panel of the dashboard plots I(q) curves for the selected task as it runs. Selecting a completed task loads its final curves from the analysis HDF5.

- Click to plot one curve; Ctrl-click to overlay multiple; Shift-click to select a range.
- Axes use log-q / log-I by default with interactive zoom and coordinate readout.
- **Auto-refresh** keeps the curve list current without disturbing manually selected plots.
- **× CF / thickness** (Final Reduced Curves panel) plots the final ASAXS curves as I × CF / thickness in cm⁻¹, with each curve's own CF per energy; the status line shows the CF range and thickness used. SAXS-only results have no CF and are marked *(no CF)*.

---

## Tools Menu

The **Tools** menu at the top of the dashboard opens additional utilities without leaving the application.

### HDF5 I(q) Viewer

A full-featured curve viewer for analysis HDF5 files. Tabs cover single frames, group averages, final curves, and Frame Stability QC. Single-frame view modes include latest frame, a specific frame, the last N frames, all frames in a group, average overlaid with individual frames, and a heatmap of frame index versus q.

Navigate between energies and groups using the selectors and arrow buttons, or use Alt ← / Alt →.

The curve list is a tree, final data first:

- **Final results** (open): each ASAXS output with its energies. For a SAXS-only task, the stitched group averages.
- **References (solvent, empty, air)**: per output, Solvent − Empty, Empty and Air at every energy.
- **Processing steps**: background-corrected and GC-normalized curves.
- **Original data (group averages)**: stitched and per-detector group averages, by group ("Group 3 · empty").

Select a heading to plot every curve in it (up to Max). Filter matches names in the tree too. Plot legends use the tree names ("Mo132-2 · air · 8.8246 keV"). Right-click: **Show HDF5 metadata of this curve** (opens the curve's file in the HDF5 Metadata tab, with the curve's group selected), Expand all / Collapse all.

Group names come from the task. ASAXS: GC, air, empty, the sample (output name) and its solvent. SAXS only has no GC, air or empty group, so its groups are named with the sample names from the Samples page (6.10.0). Files made earlier by a SAXS-only task listed the hidden GC/air/empty defaults (groups 1–3); the viewer now ignores them. They show "Group N" until the task is run again, which stores the names.

**Absolute scale: I × CF / thickness** plots each curve with the XAnoS calibration factor and sample thickness stored for it in the HDF5 (cm⁻¹), as XAnoS does with the exported files. Final ASAXS curves and their solvent / empty / air references carry a CF; other curves are plotted unscaled and marked *(no CF)*. The status line shows the CF and thickness used. Exported .dat files are not changed.

The per-energy CF is stored in `corrected_I_q_E/xanos_calibration_factor` and, from 6.8.0, also in `/entry/asaxs_outputs/<name>/metadata` (with `energy`, `energy_index`, `absolute_scale_factor`). Files made before 6.8.0 have it in `corrected_I_q_E` only (the viewer and Dashboard read it from there); **Redo Analysis** adds it to metadata.

### Frame Stability QC Tab

Automatically computed before each group average and loaded from the analysis HDF5 without re-opening raw data. The report includes frame overlays, I_i(q)/I_1(q) ratio heatmap, invariant-like and low-q intensity ratios, reduced chi-square, CorMap longest-run probability, optional Guinier Rg / I(0) and peak trends, and an advisory label (Good / Acceptable / Bad).

### HDF5 Metadata Tab

The metadata viewer is a tab of the I-q viewer (6.10.0; it was a separate window). It shows the internal tree of an HDF5 file — datasets, attributes, shapes and dtypes — with a search box, the selected item (for a group, its datasets and attributes) and a summary of all metadata/parameter groups. The file is opened read-only. Right-click a curve in the I-q list and choose **Show HDF5 metadata of this curve** to open its file with the curve's group selected. **Open HDF5...** shows any other file. Dashboard: Analysis → HDF5 Metadata opens the tab on the selected task's analysis file.

### pyFAI PONI / Mask Setup

pyFAI-calib2 runs inside this window with its own steps: Experiment settings, Mask, Peak picking, Geometry fitting, Cake & integration. Open a calibrant HDF5 file (e.g. AgBH); optionally sum more frames and enhance the rings for peak picking. The frame, detector, energy, detector-gap mask and start distance are sent to calib2, and the Mask step shows the original frame. Save the mask (.msk) in the Mask step and the PONI in Cake & integration with calib2's own buttons. The side panel shows everything sent to calib2 and everything that came back (mask, picked rings, fitted geometry, saved PONI); a saved PONI's distance becomes the next start distance for that detector. The .msk and .poni files are used in Step 4 of the task builder. Closing and reopening the window keeps calib2's load/save buttons working (6.11.0; before, Close released calib2's shared context and the reopened window's Load/Save mask, Save PONI and other file buttons did nothing).

### Online 1-D Reducer

A live reduction window that receives detector frames over ZMQ as the beamline acquires data, performs azimuthal integration immediately on each incoming frame, and displays I(q) curves in real time. SAXS, WAXS, and stitched views are available as separate tabs. On plan stop, reduced curves are exported automatically to the canonical Extracted folder.

Two detector modes, chosen under **File > Acquisition Setup**: **SAXS + WAXS** listens to both detectors and plots each exposure's SAXS/WAXS pair once both are reduced; **Single detector** listens to one detector (SAXS Pil300K or WAXS Eig1M), needs only that detector's endpoint, PONI, mask and monitor, and plots each curve as soon as it is reduced. Each mode keeps its own settings.

**Curve history (6.12.0).** The curve browser keeps every plan. Each Bluesky plan gets its own node (`<experiment> · S<scan>`, with the number of reduced SAXS and WAXS files), with one row per exposure under it. A new plan adds a node and collapses the older ones; nothing is cleared, and switching detector mode only changes the columns. Select files, or a whole plan node, then **Plot Selected** (more than 100 curves are thinned to an evenly spaced 100) or **QC SAXS / QC WAXS**. The live plan's curves are held in memory. Curves of finished plans are read back from their `*_frames_1d.h5` rows when plotted, so a long beamtime does not fill RAM. Plots are monitor-normalized, as in the live view.

The list of saved plan files is kept in `%APPDATA%\FrameByFrame\online_reducer_history.json`; the files themselves stay in `Extracted/<experiment>/<detector>/`. When the window opens, earlier plans are listed in the background. **History ▾** has **Add Saved Plans from Folder…** (searches subfolders for `*_frames_1d.h5`, e.g. a whole beamtime's `Extracted` folder), **Add Plan Files…**, **Collapse Older Plans**, **Remove Selected Plans from List** and **Clear History List…**. Removing only edits the list; no file is deleted. A file that cannot be found (e.g. a drive that is not mounted) stays in the list and is reported. Only 1-D curves are kept; detector images are shown live only.

---

## Downstream Integration

### XAnoS Components

For completed ASAXS tasks, FrameByFrame launches XAnoS Components in a separate process and forwards the exported `.dat` files automatically. The handoff is triggered from the **Reduction Complete** dialog at the end of a task, or from the task context menu at any time after completion. XAnoS performs anomalous decomposition and produces element-specific I(q) components.

### XModFit

From within XAnoS Components, saving the decomposed results forwards them to XModFit in a third isolated process for model fitting, parameter optimization, and publication-quality plots.

---

## Output Files

| File | Contents |
|------|----------|
| `<sample>_analysis.h5` | Reduced I(q) curves, propagated uncertainty, frame-stability QC, reduction timing, full provenance |
| `<sample>_<energy>.dat` | XAnoS-compatible text export for ASAXS decomposition |
| `settings.json` | Wizard state — reloaded automatically on next launch |
