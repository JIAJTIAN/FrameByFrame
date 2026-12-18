# Monitor offset: measure and optionally correct (6.21.0)

## Why
Frames are normalized as `I / monitor` (Eig1M: WPDS, Pil300K: SPDS). A fixed number of counts
`b0` in the monitor that is not beam makes `I_norm` too low by `(W - b0)/W`; the error grows where
W is small (absorbing samples, low energy, weak beam), so in an ASAXS scan it changes with energy and
fakes an I-vs-f' trend. On ASWAXS_Yb_L3 (Eig1M) the frames where the beam dropped within a block give
`WPDS = a*MonitorS + b` with `b = b0 - a*c`, b0 ~ 395, c ~ 218 counts; correcting removes a fake
+0.4 to +1.6 % rise toward the Yb edge.

## Decisions (user)
- Correction on by default only when the fit passes its checks; old tasks load with it off.
- One b0 per run and per gain setting.
- Offline reduction only (the online reducer is unchanged), both detectors.
- b0 source: this run's fit, a manual value, or off. A dark measurement comes later.
- How b0 reaches the reduction (approach 1): read every frame's monitor and reference monitor first
  (metadata only), fit, then reduce with the chosen b0.
- Push when done.

## Approaches considered
1. **Read monitors first** (chosen): one cheap metadata pass before the parallel reduction; workers get
   the b0 per frame; frames are normalized once, correctly.
2. Collect per-frame monitors from the workers and renormalize afterwards: workers average frames
   (FrameCurves never reach the main process), so averages would have to be rebuilt.
3. Reduce twice: doubles the run time.

## Design
- Module `reduction/monitor_offset.py`: read table (monitor, reference, their `_Sens`/`_Sens_Unit`),
  block fits `monitor = a*ref + b` per (energy, group) per gain setting, global fit `b = b0 - a*c`,
  checks, per-frame offset map, warnings, analysis.h5 writer and reader.
- Block qualifies: >= 8 frames (task setting), reference max/min >= 1.3 (task setting), finite,
  positive. Enters the global fit only if r >= 0.99.
- Status per gain setting: "not measurable - beam was stable" (no block), "not determinable"
  (< 3 blocks or slope spread std(a)/mean(a) < 0.05), "fitted".
- Auto mode applies a fitted b0 only if: >= 5 blocks, b0 > 0 and b0 > 3 sigma, rms <= 0.25 b0, and
  b0 < 0.5 x the smallest group-median monitor. Otherwise the reason is recorded and no correction.
- Manual mode: one value per detector, all gain settings.
- Normalization: `I / (monitor - b0)`. A frame with `monitor - b0 <= max(1, 0.1 b0)` is rejected
  with reason `monitor_at_offset`. The 6.16 monitor band still runs on the raw monitor.
- Same b0 for every group, so subtraction, GC CF and exports inherit it. Online-curve reuse applies it.
- analysis.h5: `process_01_reduction/monitor_linearity/` (per-block a, b, r, n, energy, group, setting;
  per-setting b0, c, sigmas, rms, status, applied; per-frame points of qualifying blocks; mode, source);
  `frame_filter_log/reference_monitor` and `monitor_offset`.
- Reduction input record gets `monitor_offset` (mode, reference key, thresholds, manual value) only
  when the mode is not off, so old files match old tasks; a change only warns (stage kept).
- Warning (queue, from analysis.h5): b0 / median monitor of a sample, solvent or GC group > 1 %, with
  the implied fake trend `b0/W(E_first) - b0/W(E_last)` per group.
- Dashboard: Calibration page, Monitor Normalization box: mode, reference monitor, manual values.
  "Review Monitor Offset…" next to "Review Frame Outliers…": monitor vs reference with fit lines to 0,
  b vs a with the `b0 - a*c` line, numbers and setting.

## Builder's calls (mine)
Thresholds above (r >= 0.99, 5 blocks, 3 sigma, rms 25 %, 0.5 x monitor, floor 0.1 b0); the Task
Builder's one-energy alpha estimate and the Frame Outliers frame series stay uncorrected (previews).
