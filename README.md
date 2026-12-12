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
        S1["Step 1 · Select Raw Data"]
        S2["Step 2 · Choose Reduction Mode"]
        S3["Step 3 · Sequence & Output"]
        S4["Step 4 · Detector Calibration"]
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

### Step 1 — Select Raw Data

Browse to or paste an experiment folder path. The app scans it automatically and reports how many `.h5` frame files are present per detector. Individual HDF5 files can also be selected manually when the folder convention does not apply.

**Detector Mode** controls which detector pipelines run: Pil300K only (SAXS), Eig1M only (WAXS), or both simultaneously.

---

### Step 2 — Choose Reduction Mode

Select the card that matches your experiment:

| Mode | When to use |
|------|-------------|
| **ASAXS / XAnoS** | Anomalous SAXS: data collected at 3+ energies near an element's absorption edge. FrameByFrame reduces all energies and exports XAnoS-format `.dat` files for component extraction. Next to each sample, the solvent − empty, empty and air curves are saved in `XAnos format/<name>/solvent`, `/empty` and `/air` (`energy_001_<name>_solvent.dat`, ...), with the sample's CF, thickness and energy in their headers, so they are calibrated exactly like the sample. No solvent curve is written when a pair's solvent group is the Empty or Air group (a solid sample's background). |
| **SAXS Only** | Single-energy SAXS or WAXS. Standard azimuthal integration with background subtraction and optional absolute scaling. Each group can be named with its sample on the Samples page; the name is added to that group's XAnoS file (`<name>_005_<sample>_final.dat`). |

A **Task Name** field at the top of this step names the queue entry.

---

### Step 3 — Sequence & Output

Set the acquisition geometry using the **Energies**, **Groups**, and **Frames** spinboxes. A live summary below them recomputes the total expected frame count as you type.

**Monitor normalization PV** — choose the beamline intensity monitor channel for flux normalization. Click *Scan PVs from HDF5* to read available PV keys directly from a sample file.

**Output folder** is derived automatically from the raw data location. Override it only when saving results elsewhere.

---

### Step 4 — Detector Calibration

Set a **PONI file** and **Mask file** for each active detector. The PONI file encodes beam center, sample-detector distance, and detector tilt; the mask excludes dead pixels, beamstop shadow, and module gaps.

**Common settings** — sample and glassy-carbon capillary thickness (used for transmission correction and absolute calibration), and the CPU core budget for parallel reduction.

---

### Step 5 — Samples & Finish

Assign sequence group numbers to their physical roles (GC, Air, Empty). Then define **sample / solvent pairs**: each row names one output file and maps a sample group to its solvent background group.

**Visual Rack Builder** — opens a graphical capillary rack layout where you drag and assign roles to physical positions. Assignments feed back into the pair table automatically.

Click **Add to Queue** to submit the task.

---

## Task Queue

Tasks appear as rows showing name, status, detector configuration, sequence geometry, and number of pairs. They can be added, edited, reordered, and removed while the queue is running.

Progress shows per-detector frame counts (Pil300K and Eig1M independently) and a smoothed ETA. Reduction runs multicore — one process pool job per (energy, group) pair, so 15 energies × 6 groups schedules 90 parallel jobs per detector.

When a task completes, a **Reduction Complete** dialog offers to open the result directly in **XAnoS Components** (ASAXS tasks only).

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

Select a heading to plot every curve in it (up to Max). Filter matches names in the tree too. Plot legends use the tree names ("Mo132-2 · air · 8.8246 keV"). Right-click: Expand all / Collapse all.

**Absolute scale: I × CF / thickness** plots each curve with the XAnoS calibration factor and sample thickness stored for it in the HDF5 (cm⁻¹), as XAnoS does with the exported files. Final ASAXS curves and their solvent / empty / air references carry a CF; other curves are plotted unscaled and marked *(no CF)*. The status line shows the CF and thickness used. Exported .dat files are not changed.

The per-energy CF is stored in `corrected_I_q_E/xanos_calibration_factor` and, from 6.8.0, also in `/entry/asaxs_outputs/<name>/metadata` (with `energy`, `energy_index`, `absolute_scale_factor`). Files made before 6.8.0 have it in `corrected_I_q_E` only (the viewer and Dashboard read it from there); **Redo Analysis** adds it to metadata.

### Frame Stability QC Tab

Automatically computed before each group average and loaded from the analysis HDF5 without re-opening raw data. The report includes frame overlays, I_i(q)/I_1(q) ratio heatmap, invariant-like and low-q intensity ratios, reduced chi-square, CorMap longest-run probability, optional Guinier Rg / I(0) and peak trends, and an advisory label (Good / Acceptable / Bad).

### HDF5 Structure Viewer

Browses the internal tree of any HDF5 file — datasets, attributes, shapes, and dtypes. Useful for inspecting provenance records and verifying reduction output structure.

### pyFAI PONI / Mask Setup

pyFAI-calib2 runs inside this window with its own steps: Experiment settings, Mask, Peak picking, Geometry fitting, Cake & integration. Open a calibrant HDF5 file (e.g. AgBH); optionally sum more frames and enhance the rings for peak picking. The frame, detector, energy, detector-gap mask and start distance are sent to calib2, and the Mask step shows the original frame. Save the mask (.msk) in the Mask step and the PONI in Cake & integration with calib2's own buttons. The side panel shows everything sent to calib2 and everything that came back (mask, picked rings, fitted geometry, saved PONI); a saved PONI's distance becomes the next start distance for that detector. The .msk and .poni files are used in Step 4 of the task builder.

### Online 1-D Reducer

A live reduction window that receives detector frames over ZMQ as the beamline acquires data, performs azimuthal integration immediately on each incoming frame, and displays I(q) curves in real time. SAXS, WAXS, and stitched views are available as separate tabs. On plan stop, reduced curves are exported automatically to the canonical Extracted folder.

Two detector modes, chosen under **File > Acquisition Setup**: **SAXS + WAXS** listens to both detectors and plots each exposure's SAXS/WAXS pair once both are reduced; **Single detector** listens to one detector (SAXS Pil300K or WAXS Eig1M), needs only that detector's endpoint, PONI, mask and monitor, and plots each curve as soon as it is reduced. Each mode keeps its own settings.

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
