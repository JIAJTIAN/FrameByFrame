# Finished online plan → reduction queue (Needs Attention)

## Intent

When the online reducer (FrameByFrame Viewer, opened from the dashboard) sees a plan
finish, a reduction task for that scan appears in the dashboard queue, filled with
everything that is known, status **Needs Attention**, so no measured scan is forgotten
and nothing is retyped. The user reviews it, fills what is missing, and only then runs it.

## Decisions (user, 2026-12-19)

- Every finished plan that wrote detector files becomes a task (alignment scans are not
  saved, so they never produce one).
- Approach 1: triggered by the online reducer's plan stop, inside the dashboard process.
  The standalone online reducer adds nothing.
- No change to the Bluesky plan, EasyBluesky or the server. Positions, frames, sample
  name, scan number and exit status come from EasyBluesky's `plans_log.jsonl` in the
  experiment folder.
- Status is always Needs Attention, even when everything is filled.
- Failed / aborted plans are added too; the first attention line says so.
- The same scan is never added twice.
- Version 6.26.0.

## Approaches considered

1. **Online reducer plan stop → dashboard (picked).** Carries the online PONI, mask,
   monitors and the reducer's file list. Only while the viewer is open from the dashboard.
2. Watch `plans_log.jsonl`. Works without the viewer, but no calibration to carry over.
   A later "scan for missed plans" button could reuse this.

## Design

- Viewer check box **"Add finished plans to the reduction queue"**; on by default when the
  viewer is opened from the dashboard, remembered between sessions; absent/disabled in the
  standalone reducer.
- One task per finished plan with detector files, named `<sample_name>_S<scan 4 digits>`.
- Task contents:
  - raw folder and that scan's files per detector;
  - groups = number of logged positions (no positions → 1), frames = `num_frame`,
    energies = files / (groups × frames) when that divides exactly;
  - reduction mode SAXS when there is one energy, else ASAXS; detector mode from the
    detector folders that hold files (both / Pil300K / Eig1M);
  - PONI, mask and monitor per detector from the online setup;
  - names, roles and pairs only when a positions CSV matches the logged coordinates
    (every logged position matches exactly one CSV data row); no role guessing from names.
- Attention list (`;`-separated message) names everything missing or unchecked.
- Nothing is queued to run; Run Queue only runs Ready / Queued tasks.

## Facts found (2026-12-19)

- `plans_log.jsonl` entry keys: timestamp, uid, run_uids, name, args, kwargs, exit_status,
  duration_s, scan_num. `args` = `["xtal_ene", "s_x", [...], "s_y", [...]]`;
  `kwargs.num_frame`; `kwargs.md.sample_name`, `kwargs.md.scan_num`. Written when the plan
  ends. On ESAF-305522 (12-18) all 23 energy-scan scan numbers match the raw `_S_NNNN`.
- Positions CSVs on that experiment are in the experiment folder (several of them), not in
  the raw sample folder; some rows carry role `Sample` for Empty / Water.
