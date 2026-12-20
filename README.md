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
    mode -- "ASAXS" --> H5A["Analysis HDF5\n+ ASWAXS-format .dat exports"]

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
| **ASAXS / ASWAXS format** | Anomalous SAXS: data collected at 3+ energies near an element's absorption edge. FrameByFrame reduces all energies and exports ASWAXS-format `.dat` files (read by XAnoS) for component extraction. Next to each sample, the solvent − empty, empty and air curves are saved in `ASWAXS format/<name>/solvent`, `/empty` and `/air` (`energy_001_<name>_solvent.dat`, ...), with the sample's CF, thickness and energy in their headers, so they are calibrated exactly like the sample. No solvent curve is written when a pair's solvent group is the Empty or Air group (a solid sample's background). |
| **SAXS Only** | Single-energy SAXS or WAXS. Standard azimuthal integration with background subtraction and optional absolute scaling. Each group can be named with its sample on the Samples page; the name is added to that group's ASWAXS-format file (`<name>_005_<sample>_final.dat`). |

**Detector Mode** controls which detector pipelines run: Pil300K only (SAXS), Eig1M only (WAXS), or both simultaneously.

A **Task Name** field names the queue entry. Left empty, it is filled with the raw data folder's name when you leave the Raw Data step.

---

### Step 2 — Sequence

Set the acquisition geometry using the **Energies**, **Groups**, and **Frames** spinboxes (SAXS only: one energy, not asked). A live summary below them shows the number of frame files the task needs, per detector and in total for the detector mode.

---

### Step 3 — Raw Data

The step opens with the file count the sequence needs. Browse to or paste an experiment folder path; the app scans it and reports, per detector, how many `.h5` frame files it found and whether that matches the sequence (green), or how many are missing or extra (orange). A folder holding an exact multiple of the sequence (repeated runs) also passes. Individual HDF5 files can be selected instead when the folder convention does not apply; a selection must match the count exactly.

**Output folder** is derived automatically from the raw data location. Override it only when saving results elsewhere.

**One folder per task (6.18.0).** Tasks in one folder share files that are not named after the task: the `ASWAXS format/<pair>` folders, `<detector>/groups/*.dat` and `group_summary.csv`. Whichever task ran last overwrote them (only the `*_analysis.h5` files carry the task name). So:
- The default folder is `Extracted/<raw folder>` for a task named after its raw folder, as before, and `Extracted/<raw folder>/<task name>` for any other name. Renaming a task in the Task Builder moves the default folder along; a folder you chose yourself stays.
- **Duplicate** and **Paste** give the new task its own folder when its folder is used by another task.
- **Add to Queue / Update Task** asks when another queued task, or an earlier run found in the folder (`<name>_analysis.h5`), uses the same folder: **Use Own Folder** (default), **Keep Shared Folder** or **Cancel**.

---

### Step 4 — Calibration

Set a **PONI file** and **Mask file** for each active detector. The PONI file encodes beam center, sample-detector distance, and detector tilt; the mask excludes dead pixels, beamstop shadow, and module gaps.

**Beam-stop monitor (6.21.1)** — one monitor PV normalizes every detector of the task. It follows the detector mode:

| Detectors | Beam stop in the beam | Monitor |
|---|---|---|
| SAXS + WAXS | SAXS beam stop, for both detectors | SPDS |
| SAXS only | SAXS beam stop | SPDS |
| WAXS only | WAXS beam stop | WPDS |

A name chosen by hand stays when the mode changes. The list offers both diodes (and the scalars read from the raw files when the step opens; *Scan PVs from HDF5* reads them again). Tasks already in the queue keep the monitors they were built with; loading an older task that used WPDS for Eig1M in SAXS + WAXS mode into the builder switches it to the shared monitor and says so in the status bar.

**Monitor offset (6.21.0)** — frames are normalized by $W - b_0$ instead of $W$ (the task's beam-stop monitor). If the monitor carries $b_0$ counts that are not beam, $I/W$ is too low by $(W-b_0)/W$; this is largest where $W$ is small (absorbing samples, low energies), so in an energy scan it fakes an I-vs-energy trend. Before reducing, the monitor and a reference monitor (default `MonitorS`) of every frame are read (metadata only, in parallel). In each energy/group block where the beam changed (at least 8 frames, reference max/min ≥ 1.3) the fit

$$W = a\,M + b$$

gives a slope $a$ and an intercept $b$. Air, sample and solvent positions transmit differently, so their slopes differ, and across blocks

$$b = b_0 - a\,c$$

gives $b_0$ (the normalization monitor's offset) and $c$ (the reference monitor's), one per gain setting (`*_Sens`, `*_Sens_Unit`).
- *Auto* (new tasks): $b_0$ is applied only if at least 5 blocks with $r \ge 0.99$ were fitted, $b_0 > 3\sigma$, the blocks scatter by at most 25 % of $b_0$ about the line, and $b_0$ is below half the smallest group monitor. A stable beam gives "not measurable — beam was stable" and no correction; one position gives "not determinable".
- *Manual b0*: one value per detector, for every gain setting. *Off*: the former normalization (tasks saved before 6.21.0).
- A frame with $W - b_0 \le \max(1, 0.1\,b_0)$ is rejected (`monitor_at_offset`). The same $b_0$ is used for every group, so the subtraction, the GC CF and the export inherit it. The online reducer is unchanged.
- The fit is stored in `/entry/process_01_reduction/monitor_linearity` (per block $a$, $b$, $r$, $n$; per gain setting $b_0$, $c$, their errors, rms, status, the $b_0$ applied; the frames of the blocks). `frame_filter_log` gains `reference_monitor` and `monitor_offset`.
- A warning appears when $b_0$ exceeds 1 % of a sample, solvent or GC group's monitor, with the fake trend $b_0/W(E_\mathrm{first}) - b_0/W(E_\mathrm{last})$ of each group. **Review Monitor Offset…** (Analysis menu, queue right-click) plots $W$ against $M$ with each block's line drawn to zero, and $b$ against $a$ with the $b_0 - a\,c$ line.
- Changing the setting on a finished task gives a warning ("file used monitor offset off, task says auto"); Redo Analysis applies it.

On ASWAXS_Yb_L3 (Eig1M, S_0009 + S_0010) 157 blocks give $b_0 = 394.8 \pm 6.1$ and $c = 218.3 \pm 7.6$ counts (rms 31): 1–5 % of the sample, solvent and GC monitors, a fake rise of 0.6–3.4 % from the first to the last energy.

**Saturated or dead monitor (6.23.0)** — after each detector's reduction, every frame's monitor reading is checked (no extra file reads). Two warnings, shown in the reduction log and the queue warnings; frames are not rejected, which data to trust stays your call:
- *Saturated*: blocks of two or more energies whose median sits at one ceiling (within 0.05 % of the run's highest reading, with other blocks at least 5 % lower). A real reading changes with energy, so one fixed value at several energies is a clipped diode or amplifier. The warning names the groups and energies; those frames are divided by a too-small reading, so their intensity, the transmissions and the Air/Empty subtraction from them are wrong. (Ames Mo132 WAXS, 2026-3: WPDS stuck at ~72,730 counts for Air from the second energy and the empty capillary from about the sixth.)
- *Dead*: the monitor reads the same with GC in the beam as with Air (Air/GC within 2 % of 1), or, when the monitor offset step read a reference monitor, stays flat (< 3 %) while the reference changes by more than 10 %. Normalizing by it corrects neither flux nor transmission. (2026-3: SPDS read a constant 56–810 counts, behind GC as for Air, in the Alivisatos and Liu Eig1M scans, which were normalized by WPDS; a task that uses SPDS for such data needs WPDS instead.)
- Stored in `/entry/process_01_reduction/monitor_health` (status, ceiling, Air/GC ratio, saturated blocks, warnings).

**Common settings** — sample and glassy-carbon capillary thickness (used for transmission correction and absolute calibration), and the CPU core budget for parallel reduction.

**Calibration checks (6.15.0)** — two warnings point at a PONI or mask that does not belong to the data ("maybe check the PONI or mask file"); neither blocks the task:

- *Detector position.* The calibrant frames saved next to a PONI (`<PONI folder>/<detector>/*.h5`) record where the detector stood (`WD_X/Y/Z/RY` for Eig1M, `SD_X/Y/Z` for Pil300K). When none of them matches the position in the task's raw data, the warning names the positions that differ. It appears when a task is added or updated, at the start of the run (queue log), in the solvent-scale estimate, and in the Online 1-D Reducer's *Test with Raw File*. Without calibrant frames next to the PONI nothing is said.
- *Stitch factors.* Both detectors see the same frames, so the factor that puts each group's WAXS curve on its SAXS curve should be nearly the same for every group. When a sample's factor is more than 2× (or less than ½) its solvent's (median over energies), the detectors disagree in the overlap for that sample, and the solvent scale and the WAXS part of the result are not reliable. Shown after the corrections and in the solvent-scale estimate.

Example: Er_ASWAXS_1 was reduced with a WAXS PONI calibrated at WD_Z = 1000 mm, but the data were taken at WD_Z = 600 mm. The samples' stitch factors came out 4–18× the solvent's and the fitted solvent scale 3–13. With the right PONI the scale is 1.0–1.1, and with SPDS on both detectors the stitch factor is the same for all ten groups.

---

### Step 5 — Samples & Finish

Assign sequence group numbers to their physical roles (GC, Air, Empty). **GC q range (6.21.0)**, next to the GC group, sets the q window (default 0.04–0.07 Å⁻¹ since 6.24.0; tasks saved before 6.21.0 keep 0.03–0.20; File > New Task keeps the last range used) where the glassy carbon is compared with the NIST SRM 3600 reference for the calibration factor; pick a range both detectors cover. Changing it on a finished task needs Redo Analysis. Then define **sample / solvent pairs**: each row names one output file and maps a sample group to its solvent background group.

**Visual Rack Builder** — opens a graphical capillary rack layout where you drag and assign roles to physical positions. Assignments feed back into the pair table automatically.

Click **Add to Queue** to submit the task.

#### Solvent Scale (ASAXS, 6.13.0)

The sample and solvent are not measured through exactly the same path, so the solvent is subtracted with a scale factor $\alpha$:

$$I_\mathrm{net}(q) = S(q) - \alpha\,W(q), \qquad \sigma_\mathrm{net}^2 = \sigma_S^2 + \alpha^2\sigma_W^2 + \sigma_\alpha^2 W^2$$

$S$ and $W$ are the monitor-normalized sample and solvent curves. The Empty cell cancels, so $\alpha = 1$ is exactly the old $(S-E)-(W-E)$. The **Solvent Scale** box under the group roles has four modes:

- **Global fit (all energies)**, the default for new tasks. $\alpha$ comes from the high-q window (default 0.30–0.55 Å⁻¹), where the particle term should be a power law. One $\alpha$ is shared by all energies, and each energy gets its own $P_E$:
  $$S_E(q) = \alpha\,W_E(q) + P_E\,q^{-n}$$
  The weighted linear least-squares fit runs on the curves that are actually subtracted (the stitched SAXS+WAXS curves when both detectors are used). This works without a solvent peak. If no energy has 10 points in the window, the setup value is used and the run says so.
- **No scaling (α = 1)** (6.19.1) — the solvent is subtracted as measured; nothing is fitted and the α field is locked at 1. The value typed before comes back when you switch to another mode.
- **Fixed** — the value entered (1.0 = no scaling). Tasks saved before 6.13.0 load as Fixed 1.0.
- **From thicknesses** — $\alpha$ = Sample thickness ÷ Solvent thickness.

**Estimate from Data** reads a few frames of one energy from the raw files, stitches them the same way the run does, and shows $\alpha \pm \sigma$ plus the suggested sample thickness $\alpha \times$ solvent thickness. **Use alpha × solvent thickness as Sample thickness** copies that value into the field. **Run: Sample thickness = fitted alpha × solvent thickness** does the same with the all-energy fit when the task runs. The fitted value, its error, the q window, $n$, $\chi^2_\mathrm{red}$ and the per-energy values are written to `asaxs_outputs/<pair>/metadata/solvent_scale_*`.

**Outlier energies (6.16.0).** The thickness does not change with energy, so an energy whose own $\alpha$ is more than 25 % and more than 5 MAD from the median of all energies' $\alpha$ is left out of the global fit (never half or more of the energies). It is printed in the log and listed in `solvent_scale_energies_excluded`; its own $\alpha$ stays in `solvent_scale_per_energy`. In Er_ASWAXS_1 the monitor glitch above gave energy 5 of 2 % Er its own $\alpha \approx 190$; with it in the fit, $\alpha = 0.80$ ($n = 1$, $\chi^2_\mathrm{red} = 29$); without it, $\alpha = 1.10$ ($n = 2.3$, $\chi^2_\mathrm{red} = 2.3$).

Fit $\alpha$ on the stitched curves, not on one detector. Stitching rescales each group's WAXS onto its SAXS, so the two values differ. On FC_AuSiO2 the stitched fit gave $\alpha = 1.069$ while Eig1M alone gave $0.994$, so $\alpha = 1$ left about 7 % of the solvent in the stitched result.

**Particle term $n$** — choose the one that matches the system:

| $n$ | System | Note |
|---|---|---|
| 4 | compact particles with sharp interfaces (metal NPs, silica, core–shell) | Porod's law, $I \propto 2\pi\Delta\rho^2 S_v\,q^{-4}$ |
| 3 (3 – 4) | rough or fractal surfaces | surface fractal, $n = 6 - D_s$ |
| 2 | Gaussian chains, unfolded proteins, polymer corona, thin discs | Debye high-q limit; IDPs give a Kratky plateau |
| 5/3 | swollen chains in good solvent | $n = 1/\nu$ with $\nu \approx 0.588$ |
| fit | unknown; one $n$ in 1–4.5 for all energies | in a narrow window $n$ trades off against the solvent slope, so its spread is added to $\sigma_\alpha$ |

No power law applies when the window still holds form-factor oscillations (small clusters, folded proteins) or Bragg peaks: move the window or use Fixed or From thicknesses. On FC_AuSiO2, $\alpha$ moved by only 0.5 % between $n = 4$ and $n = 2$.

References: Porod's law ([overview](https://en.wikipedia.org/wiki/Porod's_law), [SasView Porod model](https://www.sasview.org/docs/user/models/porod.html)); surface and mass fractals and the unified fit (Beaucage, *J. Appl. Cryst.* 28, 717 (1995), [doi:10.1107/S0021889895005292](https://doi.org/10.1107/S0021889895005292); [SasView unified power-Rg](https://www.sasview.org/docs/user/models/unified_power_Rg.html)); polymer chains $q^{-2}$ and $q^{-1/\nu}$ ([Hammouda, *Characterizing polymer structure with SAS*, J. Appl. Phys. 129, 171101](https://pubs.aip.org/aip/jap/article/129/17/171101/1056550/Characterizing-polymer-structure-with-small-angle)); unfolded proteins and Kratky plots ([Receveur-Bréchot & Durand](https://pmc.ncbi.nlm.nih.gov/articles/PMC3394175/), [BioXTAS RAW tutorial](https://bioxtas-raw.readthedocs.io/en/latest/tutorial/s1_kratky.html)); diffuse interfaces $q^{-4}e^{-\sigma^2q^2}$ ([arXiv:1307.0358](https://arxiv.org/pdf/1307.0358)); buffer over-subtraction ([SSRL SAXS primer](https://www-ssrl.slac.stanford.edu/smb-saxs/content/data-analysis-primer)).

#### Invariant Normalization (ASAXS, 6.24.0; scaled to the first energy since 6.25.0)

The **Invariant Normalization** box under Solvent Scale scales each energy of a sample's final curve to the scattering invariant of the first energy (off by default). It is not an absolute normalization: the first energy keeps its curve and its absolute scale, and every other energy gets the same absolute invariant:

$$Q^* = \int_{q_\min}^{q_\max} q^2\, I(q)\, dq, \qquad k_E = \frac{s_1\, Q^*_1}{s_E\, Q^*_E}, \qquad I_\mathrm{norm}(E) = k_E\, I(E), \qquad \sigma_\mathrm{norm} = k_E\sqrt{\sigma^2 + \left(I\,\frac{\sigma_k}{k}\right)^2}$$

with $s = \mathrm{CF}/\mathrm{thickness}$ of each energy (all $s = 1$ when a CF is missing), $1$ the first energy (lowest energy index, the first measured) and $\sigma_k/k = \sqrt{(\sigma_{Q^*_1}/Q^*_1)^2 + (\sigma_{Q^*_E}/Q^*_E)^2}$ ($k_1 = 1$, no added error).

$Q^*$ is a trapezoid sum over the measured points with $I > 0$: NaN points and points with $I \le 0$ (noise and subtraction leftovers, mostly at high q, which the $q^2$ weight would otherwise make dominant) are skipped; their number is in `metadata/invariant_points_skipped`. For the particle scattering $Q^* = 2\pi^2\phi(1-\phi)\Delta\rho^2$, i.e. the amount of material times its contrast squared, so it puts samples with different concentrations on one scale for shape comparison. Hover over the box for the same explanation.

- **Order.** It is the last step, after the solvent/Empty and fluorescence subtraction. Before subtracting, $Q^*$ would mostly measure the solvent and the cell; sample and solvent would be scaled by different factors, so the solvent would no longer cancel; and a constant fluorescence level $c$ adds $c\,(q_\max^3 - q_\min^3)/3$ to $Q^*$.
- **q range.** Default: **0.003–0.15 Å⁻¹**, clipped to the data. Below 0.003 sit the beam-stop-edge points; above 0.15 the subtraction leftovers. On FC_ASWAXS_Zn_1wtNP_100Pep_500Tb_500Zn (particles settling during the scan, sample amount 0.68–1.23 of its median) this window leaves 0.6–0.8 % spread between the 30 energies at q < 0.05, against 18 % unnormalized and 3.8 % with the QC low-q mean intensity. The whole range failed there ($Q^* < 0$ from the negative WAXS tail; still 18 % with the negatives skipped). **Whole q range** uses every point with $I > 0$.
- **Kratky Preview…** plots $q^2 I$ of the task's final sample curves (one per energy, before the normalization, read from the task's analysis.h5; **Open Analysis File…** for another run) with the $Q^*$ window shaded. Drag the window or type it; the line under the plot gives the points used and skipped and $q^2 I$ at the window end in % of its peak (keep it below a few %), and warns when more than 5 % of the points are $\le 0$. **Use This q Range** copies the window to the task.
- **Every energy gets its own factor**, so every normalized curve has the first energy's absolute $Q^*$. Since $Q^* \propto \Delta\rho^2$ changes with $f'$ near the edge, this also removes most of the anomalous intensity change between energies; the curves show how the shape changes. On FC_AuSiO2 the whole-range $Q^*$ before normalization falls to 0.58 of its 10.92 keV value at 11.92 keV.
- **Outputs.** `I_final` and the `asaxs_outputs/<pair>/corrected_I_q_E/I` are $k_E I$; the components file keeps `I_before_invariant`, and `process_02`/`process_03` keep the curve before normalization. $k_E$ is in `corrected_I_q_E/invariant_scale` and $Q^*$ of each energy (before scaling, unscaled units) in `corrected_I_q_E/invariant_Q`; $\sigma_{Q^*}$, the reference energy, the q range used and the settings are in `metadata/invariant_*`. The CF and thickness still apply: the sample's ASWAXS-format files keep the GC CF and thickness, and the I-q viewer shows the absolute scale. The solvent, Empty and Air reference curves are not normalized.
- If the window holds fewer than 2 points or $Q^* \le 0$, the sample is left unnormalized and the task shows a warning. Changing these settings on a finished task needs Redo Analysis.

---

## Commands and Shortcuts

Each command has one home (6.11.1):

- **Menu bar** — application-level only. **File** (the queue file): New Queue (Ctrl+Shift+N), Open Queue… (Ctrl+O), Save Queue (Ctrl+S), Save Queue As… (Ctrl+Shift+S), Recover Completed Results…, Clear Queue, Exit (Ctrl+Q). **Analysis**: Review Frame Outliers…, Send to XAnoS Components, HDF5 I-q Plot Viewer (Ctrl+I), HDF5 Metadata, Open Output Folder. **Tools**: pyFAI PONI / Mask Setup, Online 1-D Reducer (the I-q Plot Viewer and the Online 1-D Reducer open the same FrameByFrame Viewer window, 6.22.0), Sample Position / Pair Planner, XAnoS Components, XModFit, Settings…. **Help**.
- **Toolbar** — the everyday commands in workflow order: New Task (Ctrl+N), Edit Task | Start Queue (F5), Stop (Shift+F5), Redo Analysis | I-q Viewer, Frame Outliers, Output Folder. Stop is active only while the queue runs.
- **Queue right-click menu** — everything about the selected task(s): Edit Task (Ctrl+E), Run Task (Ctrl+F5), Redo Analysis, Review Frame Outliers, Send to XAnoS, Open Output Folder, Copy / Paste / Duplicate (Ctrl+C / Ctrl+V / Ctrl+D), Move Up / Down (Ctrl+↑ / Ctrl+↓), Set Status…, Delete Task (Del, last).
- **Tabs** — Task Builder (Ctrl+1) and Dashboard (Ctrl+2).

All shortcuts work anywhere in the window. Destructive commands (Clear Queue, Delete Task) are never on the toolbar, away from Start/Stop.

**Cursor readout (6.21.2).** Every plot has a line under it that reads the cursor while the mouse is over an axes: the Dashboard's final curves, the frame-outlier and monitor-offset review windows, Frame Stability QC, the online reducer's I(q) and detector images, and the HDF5 I-q viewer. It shows the plot's title, the position in data units (log axes read as real values, e.g. `q = 0.0523, I(q) = 1.2e-3`), the nearest plotted point within 15 pixels with its curve name, and on detector images the pixel value (`masked/gap` for module gaps). The text can be selected and copied.

## Task Queue

Tasks appear as rows showing name, status, detector configuration, sequence geometry, and number of pairs. They can be added, edited, reordered, and removed while the queue is running.

Progress shows per-detector frame counts (Pil300K and Eig1M independently) and a smoothed ETA. Reduction runs multicore — one process pool job per (energy, group) pair, so 15 energies × 6 groups schedules 90 parallel jobs per detector.

When a task completes, a **Reduction Complete** dialog offers to open the result directly in **XAnoS Components** (ASAXS tasks only).

### Finished plans become tasks (6.26.0)

With the FrameByFrame Viewer opened from the Dashboard and **Add finished plans to the reduction queue** ticked (next to Start/Stop; on by default, remembered; not offered in the standalone reducer), every plan the online reducer sees finish with detector files adds one task, `<sample_name>_S<scan, 4 digits>`, to the queue. Its status is always **Needs Attention**, also when everything is filled, so nothing runs until you have checked it (Edit Task → Update, or Set Status).

- **Where the facts come from.** Raw folder, sample name and scan number from the raw file names (`<sample>/<Pil300K|Eig1M>/<sample>_S_NNNN_*.h5`). Positions, frames (`num_frame`) and exit status from the plan's line in EasyBluesky's `plans_log.jsonl` in the experiment folder (the parent of the sample folder); that line is written when the plan ends, so the Dashboard looks for it for up to 60 s and then adds the task anyway with "plan log entry not found".
- **Sequence.** groups = number of logged positions (none: 1), frames = `num_frame`, energies = files ÷ (groups × frames) only when that divides exactly (this scan's files on disk, else the files the reducer received); otherwise no file lists are filled and the counts found are listed. One energy → SAXS (the plan's sample name is the SAXS name), more → ASAXS. Detector mode from the detector folders holding this scan's files. PONI, mask and monitor from the online setup.
- **Names and roles** only from a positions CSV (sample folder first, then experiment folder) in which every logged position matches exactly one row on the logged motor columns within 0.001 mm. Roles are taken as written (a row with role Sample is a sample, even if it is called Water); samples are paired with their `solvent_group`, else the nearest Solvent. Several matching CSVs that agree: one is used and the others named; CSVs that disagree: no roles. No role is guessed from a name.
- **Attention lines** say what is missing or unchecked: failed / aborted plans first (with file counts), no Solvent / Empty / GC / Air position, counts that do not divide, the queue's own preflight problems.
- The same scan (raw folder + scan number) is never added twice.

---

## Frame Outlier Filtering

Bad frames are found in two steps, both per detector group (groups are never compared with each other):

1. **Across energies (6.9.0).** Below an absorption edge, f′(E) changes monotonically towards the edge and f″(E) stays nearly constant, so each group's intensity changes smoothly and monotonically between adjacent energies (Stuhrmann 1985; Ballauff & Jusufi 2006, *Colloid Polym. Sci.* 284:1303; Sztucki et al. 2012). Groups without the resonant element (GC, air, empty cell, solvent) change only through absorption and detector/monitor efficiency, which are smooth too.
   - **Populations.** Within each energy the frames are split into populations: frames that agree within their frame-to-frame noise, in three q bands. The noise is taken from the quietest runs of consecutive frames, so a wandering majority cannot hide a steady minority.
   - **Trend test.** Each energy must lie between its neighbouring energies, within 10 % (`--energy-trend-tolerance`; 0 turns the check off). It is also compared with the brackets that skip one neighbour, so two adjacent bad energies cannot vouch for each other. The first and last energies are compared with a straight continuation, at twice the tolerance. Air and the empty cell may have a real shallow minimum, and points at the edge may fall steeply; neither counts as an outlier.
   - **Majority off trend.** By default an energy uses all its frames, exactly as before. If that is off the trend but a population of frames is on it, the population is used (*majority off trend, minority used*). This works whether the bad frames form one block or wander, as in Mo132_Yb on 2026-12-12: at 8.6994 keV, sample frames 1–8 were steady and frames 9–20 wandered 0.8–1.3×; the 8 steady frames are used (7 kept).
   - **Nothing fits.** If no population fits the trend, the energy is flagged and its frames are kept.
2. **Within an energy.** The MAD modified-z filter on total intensity (`--outlier-zmax`, default 3.5) runs as before. When an energy switched population, the filter is centred on the chosen population.
3. **Monitor glitches (6.16.0).** A frame whose monitor is below ½ or above 2× its group's median monitor at that energy is dropped (reason `monitor_outlier`), also when the frames were chosen by hand. The filters above use raw totals and cannot see a bad monitor: in Er_ASWAXS_1, Pil300K frame S_0023_0944 (2 % Er, energy 5) read SPDS = 1 instead of ~3500 while its image was normal, so its normalized curve, and the group average, came out 176× too high.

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

The results are stored in `/entry/process_01_reduction/energy_trend_qc` (status, populations, excess per q band, tolerance). `frame_filter_log` gains each frame's `frame_total_intensity` and `population`. Rejection reasons are `total_intensity_outlier`, `energy_trend_off_trend_population`, `human_choice_other_population` or `monitor_outlier`.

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

### FrameByFrame Viewer (6.22.0): live curves and HDF5 files in one window

**Online 1-D Reducer** and **HDF5 I-q Plot Viewer** (Ctrl+I) now open the same window. The live Setup panel stays under File → Acquisition Setup…; listening to the detectors works as before. From the Dashboard with a task selected, the task's output files are added to the Files list.

The left column has three lists. One selection runs across them: **Plot Selected** plots everything selected in all three.

- **Live**: one node per Bluesky plan, SAXS/WAXS paired by file name, as before. Saved plans (`*_frames_1d.h5`) stay listed here, and a frames_1d file opened under Files also lands here.
- **Files**: any HDF5 opened with **Open… → HDF5 Files… / Folder…** (or File → Open HDF5…). The viewer works out what each file is:
  - analysis.h5 results appear in the section tree described below;
  - saved Processed files go to Processed;
  - raw detector frames are listed by experiment folder, SAXS and WAXS of one exposure on one row.
  - A file that is none of these is named in the status line with the reason.
- **Processed**: curves made in this session with **Average** or **Subtract & Keep**. Each one remembers its inputs, the background and the factor (see the tooltip). **Save…** writes them all to one HDF5 file, which Open… reads back. Closing the window with unsaved Processed curves asks first.

**Background.** Select a curve in any list and press **Background**. The background bar under the plot names it and holds the factor (default 0.99, plotted = curve − factor × background). Every later plot is shown minus the background until **Clear**, including the live view with Follow Latest on.

There is one background slot each for SAXS, WAXS and Combined (stitched analysis.h5) curves. Selecting a SAXS and a WAXS curve together fills both slots. A curve uses the background of its own kind. If that slot is empty and only one background is set, that one is used and the status line says so.

Live, raw and frames_1d curves are I/monitor, while analysis.h5 curves are corrected further. Mixing the two levels is allowed as a quick look, with a warning in the status line.

**Average** puts the mean of the selection into Processed, one curve per detector: $\bar I=\frac{1}{N}\sum I_i$, $\sigma_{\bar I}=\frac{1}{N}\sqrt{\sum\sigma_i^2}$, on the first curve's q grid within the common q range. Curves of different energies (more than 0.5 eV apart), or whose q ranges do not overlap, are not averaged.

**Subtract & Keep** puts the selection minus the background into Processed. **Export ASWAXS format…** writes the selected curves as an ASWAXS-format series for XAnoS (see *ASWAXS format (6.27.0)* below). The I-q viewer's sample–background pair table is gone: Subtract & Keep, Processed and Export do its job.

#### ASWAXS format (6.27.0)

The exported text files are now named after their format: the pipeline writes `ASWAXS format/<name>/energy_001_<name>_final.dat`, … and `aswaxs_file_list.txt` (until 6.26: `XAnos format/` and `xanos_file_list.txt`). The files are the same, with the header XAnoS reads (`Energy=`, `CF=`, `Thickness=`, `xrf_bkg=`, `metadata_json=`, `col_names=`, `columns=`); only the `format` text in `metadata_json` now says "ASWAXS format reduced I-q curve (XAnoS-readable)". The program XAnoS Components keeps its name, and so do the HDF5 datasets (`xanos_calibration_factor`).

Results written before 6.27.0 still open: **Send to XAnoS Components** takes each output from `ASWAXS format/<name>`, else from `XAnos format/<name>` (never both); Continue treats an old `XAnos format` folder as present and does not export again; a SAXS group rename seen in the old folder writes the new folder. Redo / restart only writes, and checks, `ASWAXS format`; an old `XAnos format` folder is left as it is.

**Export ASWAXS format…** in the FrameByFrame Viewer (Live, Files, Processed; a selected heading counts as all its curves):

1. Choose a folder, then a name (suggested: the selection's ASAXS output name, or the common start of its file names without `_analysis` / `_S_NNNN_…`).
2. The curves are written as `energy_001_<name>_final.dat`, `energy_002_…` in **ascending energy**, and `aswaxs_file_list.txt` lists them in that order: the pipeline's layout, ready for XAnoS.
3. **Unscaled I.** The files hold I as plotted (a background subtraction stays applied) but never × CF / thickness: each curve's CF and thickness are in its header and XAnoS applies them. With *Absolute scale* ticked, the files are identical to unticked ones and the status line says so. (Before, a ticked export wrote I × CF / t *and* the CF / thickness header, so XAnoS scaled twice.) Analysis.h5 curves get the CF and thickness of their row. An **average** keeps the CF, thickness and xrf_bkg when all its curves share them (e.g. repeats at one energy of one task); if they differ, the average has none and the Average status line says so. Subtract & Keep curves keep theirs, and saved Processed files store them. Live and raw curves have none (CF = 1, thickness = 1).
4. **Every curve has its energy.** A curve's energy comes with it (analysis.h5 row, raw `Mono_Energy`, frames_1d, Processed; Subtract & Keep keeps it, Average takes the mean). If it is missing, it is read again from the source file: the analysis.h5 group of the curve, or the raw file's `Mono_Energy` (read-only). Still none: nothing is written and the status line names the curves. `Energy=nan` is never written.
5. **Same energy.** Curves within 0.5 eV of each other (a SAXS and a WAXS curve, two samples) are listed in a warning; Continue writes them all, equal energies in list order, each with its own number; Cancel writes nothing.
6. Files of that name already in the folder are only replaced after a question (it also names files of an earlier, longer export that would stay behind).

**Follow Latest.** Following replaces only the Live curves in the plot; curves selected under Files or Processed stay overlaid for comparison. Selecting in Files or Processed does not pause following. Selecting or double-clicking Live rows pauses it, as before.

**Raw frames.** Plotting a raw row gives its curve in one of three ways:

1. the online reducer's frames_1d row for that file (same name and size), if there is one;
2. this PC's cache, `%LOCALAPPDATA%\FrameByFrame\frames_1d_cache`;
3. integration with the Acquisition Setup's PONI/mask, done exactly as the online reducer does it, then cached on this PC.

Nothing is written next to the data, and raw files are only read. The monitor follows the beam-stop rule: SPDS when the partner detector's file exists (a SAXS+WAXS measurement), otherwise that detector's beam-stop diode.

If the setup has no PONI/mask for a detector, or the mask size does not match the image, the viewer asks once for a PONI and a mask. Selecting one raw row shows its frames under Detector Images. QC SAXS / QC WAXS also work on selected raw rows.

**Tabs**: I-q Curves (with log q / log I / errors / legend / Absolute scale), Detector Images, Frame Stability QC (live or raw selection; otherwise the QC stored in the selected analysis file), HDF5 Metadata.

#### analysis.h5 curves in the Files list

A full-featured curve viewer for analysis HDF5 files. Tabs cover single frames, group averages, final curves, and Frame Stability QC. Single-frame view modes include latest frame, a specific frame, the last N frames, all frames in a group, average overlaid with individual frames, and a heatmap of frame index versus q.

Navigate between energies and groups using the selectors and arrow buttons, or use Alt ← / Alt →.

The curve list is a tree, final data first:

- **Final results** (open): each ASAXS output with its energies. For a SAXS-only task, the stitched group averages.
- **References (solvent, empty, air)**: per output, Solvent − Empty, Empty and Air at every energy.
- **Processing steps**: background-corrected and GC-normalized curves.
- **Original data (group averages)**: stitched and per-detector group averages, by group ("Group 3 · empty").

Select a heading to plot every curve in it (up to Max). Filter matches names in the tree too. Plot legends use the tree names ("Mo132-2 · air · 8.8246 keV"). Right-click: **Show HDF5 metadata of this curve** (opens the curve's file in the HDF5 Metadata tab, with the curve's group selected), Expand all / Collapse all.

Group names come from the task. ASAXS: GC, air, empty, the sample (output name) and its solvent. SAXS only has no GC, air or empty group, so its groups are named with the sample names from the Samples page (6.10.0). Files made earlier by a SAXS-only task listed the hidden GC/air/empty defaults (groups 1–3); the viewer now ignores them. They show "Group N" until the task is run again, which stores the names.

**Absolute scale: I × CF / thickness** (option above the plot) plots each curve with the GC calibration factor (CF) and sample thickness stored for it in the HDF5 (cm⁻¹), as XAnoS does with the exported files. Final ASAXS curves and their solvent / empty / air references carry a CF; other curves are plotted unscaled and marked *(no CF)*. The status line shows the CF and thickness used. It changes the plot only: exported .dat files always hold the unscaled I, with the CF and thickness in the header (6.27.0).

The per-energy CF is stored in `corrected_I_q_E/xanos_calibration_factor` and, from 6.8.0, also in `/entry/asaxs_outputs/<name>/metadata` (with `energy`, `energy_index`, `absolute_scale_factor`). Files made before 6.8.0 have it in `corrected_I_q_E` only (the viewer and Dashboard read it from there); **Redo Analysis** adds it to metadata.

**Background subtraction on a log I axis (6.21.4).** Where the background is larger than the sample (factor too high, or the wrong background), sample − factor × background is ≤ 0 and cannot be drawn on log I. Those points are no longer dropped silently, which made a SAXS+WAXS curve look as if only SAXS (or only WAXS) had been plotted: negative points are drawn as hollow markers at |I| in the curve's colour, and the status line gives how many points are ≤ 0 and over which q range. Subtracting a background from a **Final results** curve, or from a background-subtraction / GC-normalization processing step, adds a note that its background is already removed; use the group averages (Original data, References) as sample and background. Plots without a background are unchanged.

#### Frame Stability QC Tab

Automatically computed before each group average and loaded from the analysis HDF5 without re-opening raw data. The report includes frame overlays, I_i(q)/I_1(q) ratio heatmap, invariant-like and low-q intensity ratios, reduced chi-square, CorMap longest-run probability, optional Guinier Rg / I(0) and peak trends, and an advisory label (Good / Acceptable / Bad).

#### HDF5 Metadata Tab

The metadata viewer is a tab of the FrameByFrame Viewer (6.10.0; it was a separate window). It shows the internal tree of an HDF5 file — datasets, attributes, shapes and dtypes — with a search box, the selected item (for a group, its datasets and attributes) and a summary of all metadata/parameter groups. The file is opened read-only. Right-click a curve under Files and choose **Show HDF5 metadata of this curve** to open its file with the curve's group selected. **Open HDF5...** shows any other file. Dashboard: Analysis → HDF5 Metadata opens the tab on the selected task's analysis file.

### pyFAI PONI / Mask Setup

pyFAI-calib2 runs inside this window with its own steps: Experiment settings, Mask, Peak picking, Geometry fitting, Cake & integration. Open a calibrant HDF5 file (e.g. AgBH); optionally sum more frames and enhance the rings for peak picking. The frame, detector, energy, detector-gap mask and start distance are sent to calib2, and the Mask step shows the original frame. Save the mask (.msk) in the Mask step and the PONI in Cake & integration with calib2's own buttons. The side panel shows everything sent to calib2 and everything that came back (mask, picked rings, fitted geometry, saved PONI); a saved PONI's distance becomes the next start distance for that detector. The .msk and .poni files are used in Step 4 of the task builder. Closing and reopening the window keeps calib2's load/save buttons working (6.11.0; before, Close released calib2's shared context and the reopened window's Load/Save mask, Save PONI and other file buttons did nothing).

### Online 1-D Reducer

Part of the FrameByFrame Viewer from 6.22.0 (see above): the Live list, the plot and Detector Images are the online reducer's. A live reduction window that receives detector frames over ZMQ as the beamline acquires data, performs azimuthal integration immediately on each incoming frame, and displays I(q) curves in real time. SAXS, WAXS, and stitched views are available as separate tabs. On plan stop, reduced curves are exported automatically to the canonical Extracted folder.

Two detector modes, chosen under **File > Acquisition Setup**: **SAXS + WAXS** listens to both detectors and plots each curve as soon as it is reduced; neither detector waits for the other (6.21.3). The SAXS and WAXS files of an exposure share one row, matched by file name, and the plot shows the newest row with whatever curves it has; a column with no file of that name shows —; **Single detector** listens to one detector (SAXS Pil300K or WAXS Eig1M), needs only that detector's endpoint, PONI, mask and monitor, and plots each curve as soon as it is reduced. Each mode keeps its own settings.

**Curve history (6.12.0).** The curve browser keeps every plan. Each Bluesky plan gets its own node (`<experiment> · S<scan>`, with the number of reduced SAXS and WAXS files), with one row per exposure under it. A new plan adds a node and collapses the older ones; nothing is cleared, and switching detector mode only changes the columns. Select files, or a whole plan node, then **Plot Selected** (more than 100 curves are thinned to an evenly spaced 100) or **QC SAXS / QC WAXS**. Only the newest 1000 saved curves per detector stay in memory, also during a long plan (6.21.1; an overnight 1 Hz plan held ~1.4 GB before). Older curves, of the live plan or of finished plans, are read back from their `*_frames_1d.h5` rows when plotted or used for QC and go back to disk afterwards; the window and the reducer take turns on the live file, so a read-back never costs a saved row. Batched Bluesky `event_page` messages are split into single events, so every frame in a page is reduced. Plots are monitor-normalized, as in the live view.

The list of saved plan files is kept in `%APPDATA%\FrameByFrame\online_reducer_history.json`; the files themselves stay in `Extracted/<experiment>/<detector>/`. When the window opens, earlier plans are listed in the background. **History ▾** has **Add Saved Plans from Folder…** (searches subfolders for `*_frames_1d.h5`, e.g. a whole beamtime's `Extracted` folder), **Add Plan Files…**, **Collapse Older Plans**, **Remove Selected Plans from List** and **Clear History List…**. Removing only edits the list; no file is deleted. A file that cannot be found (e.g. a drive that is not mounted) stays in the list and is reported. Only 1-D curves are kept; detector images are shown live only.

**Detector image range (6.17.0).** Above the images, each detector has an intensity-range box: **Auto** (default) scales each new image from its lowest to its highest pixel and shows that range in the boxes; untick it to type a fixed **Min** / **Max** in counts, which then applies to every following image (the colour scale stays logarithmic). Max ≤ Min turns the boxes red and keeps the current scale. The setting is remembered between sessions. Gap and dead pixels (the largest value of an unsigned detector type, e.g. 4294967295 on the Eiger) are drawn blank and left out of the auto range; before, they set the top of the scale and the WAXS image looked black.

**Detector image mask (6.19.0).** Each detector's image box also has a **Mask** drop-down for the mask the reducer integrates with: **Off** (default) shows the image as recorded, **Hide** draws masked pixels blank, **Shade** tints them cyan over the image so you can check that the mask lines up with the beamstop and module gaps. With Hide or Shade the Auto range comes from the unmasked pixels only, so a hot pixel under the mask no longer sets the scale. The drop-down is greyed out until an image arrives with its mask, and the choice is remembered between sessions.

**Setup inputs (6.14.0).** Each input checks what it can as you type, and **Save & Close Setup** and **Start** check the rest before anything runs:

- **PONI** and **Mask**: Browse offers only `*.poni` files and only `*.msk *.edf *.npy` masks. It opens in the first of: the folder of a PONI/mask picked in this session (so the other three files are found in the same folder); the sample folder of the latest raw file received, or the folder above it when it holds PONI/mask files; the folder picked last time (remembered across sessions); the data folder on this PC (*Same folder on this PC*). The raw-frame PONI question in the viewer follows the same rule. A field with a missing file or the wrong file type is outlined red. Paths pasted from Explorer's *Copy as path* (with quotes) are accepted.
- **ZMQ endpoint** must be `tcp://<host>:<port>`. Both detectors may share one endpoint, but then their Bluesky detector names must differ.
- **Monitor** (6.21.1): in SAXS + WAXS mode one **Monitor (both detectors)** drop-down, default SPDS: the SAXS beam stop normalizes both detectors. In single-detector mode the monitor defaults to that detector's beam stop (SPDS for SAXS, WPDS for WAXS). Every drop-down lists both diodes (SPDS, WPDS, SPD, WPD, I0, Monitor) and takes any typed name. Settings saved before 6.21.1 keep their SAXS monitor for both.
- **Test with Raw File…** (one per detector) reads one raw frame read-only. It checks the HDF5 dataset, frame size against mask against PONI detector, and the monitor value, then fills the monitor list with the scalars found under `entry/instrument/NDAttributes` (gain settings such as `SPD_Sens` last).
- At Save and Start, each PONI and mask is loaded, and the run is refused when:
  - a file is not a pyFAI PONI (no `Distance` entry);
  - the mask size differs from the PONI's detector (e.g. the SAXS mask in the WAXS slot);
  - the mask hides every pixel;
  - both detectors use the same PONI or mask.
- You are asked to confirm before continuing when:
  - the PONI names the other detector family (Pilatus in the WAXS slot);
  - the folder on this PC cannot be reached.
- The server data folder must be a Linux path, with both folders filled or both empty.
- **Max wait for unfinished file** starts at 0.5 s. With 0 s, a frame the detector was still closing failed immediately.
- The unused **Fallback title** field is gone. The experiment name always came from the raw-file folder.

**Robustness (6.14.0):**

- **Refused endpoint**: the listener now stops cleanly (it used to hang the thread while the window still said "Listening"), and the run is stopped with it.
- **One name per file**: a frames_1d file is listed once however its path is spelled (`Y:/` vs `Y:\`; the engine no longer turns mapped drives into `\\server\share` paths). Adding a folder while a plan is running skips the file being written.
- **Failed saves**: a failed append loses only that row, instead of ending saving for the rest of the plan.
- **Server-side resource paths** are translated on Windows.
- **History list** is written atomically; an unreadable list is kept as `online_reducer_history.json.unreadable` instead of being overwritten.
- **After Stop**: documents that arrive after Stop open no new plan, and Run ▸ Stop is disabled while stopped.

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
| `ASWAXS format/<name>/energy_NNN_<name>_final.dat` + `aswaxs_file_list.txt` | ASWAXS-format text export (read by XAnoS) for ASAXS decomposition; `XAnos format/…` before 6.27.0 |
| `settings.json` | Wizard state — reloaded automatically on next launch |
