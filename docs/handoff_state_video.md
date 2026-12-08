# Handoff: brain-state video (event-locked BOLD averages)

Status: design agreed, data inventory pending. The new repository has not been
created yet (the owner creates it on GitHub; the session then attaches it).
This file lives in DecomposingfMRI until then and should be copied to the new
repo's `docs/` as its first commit.

## 1. Goal

A short video per brain state: the mean voxel/vertex BOLD of every participant
around each occurrence of the state, cortex on an inflated surface (style of a
continuous vertex map with sulcal background, thresholded) plus subcortex, with
a plot underneath showing, for each frame, the percentage of the averaged
episodes that are in the state at that moment.

Second use (project 2): the same machinery for responses to stimulus events
(annotations of the film). So the core is **generic event-locked averaging**;
brain states are just one source of events.

## 2. Design decisions (agreed with the owner)

* **Alignment, not duration matching, by default.** Episodes of exactly the
  mean dwell time are rare (dwell times are skewed: most episodes last 1–2 TRs)
  and selecting by duration conditions on noise. Default: align every episode
  on its entry TR, window e.g. −3 s … +6 s.
* **Second mode, kept on purpose: `duration`.** The owner wants to see any
  oscillation visible to the eye inside a state. Onset-locked averaging washes
  out oscillations not phase-locked to entry, so also offer:
  * `duration`: only episodes of length D (± tolerance), aligned on entry;
  * `center`: aligned on the episode midpoint;
  * `stretch`: each episode resampled to a fixed number of frames (0–100% of
    its length).
  Limits to state in the output: nothing faster than Nyquist (TR 1 s →
  0.5 Hz; TR 1.49 s → 0.34 Hz) and nothing outside the band-pass the data
  already carries (configs say `bandpass: [0.01, 1.0]`, `already_applied`).
* **Occupancy curve under the brain.** For each frame, % of the integrated
  episodes in the state. Note for the caption: under onset alignment the curve
  is 0% at −1 TR, 100% at 0 and then decays (a survival curve), so it is not
  bell-shaped; under `center` alignment it is symmetric and peaked. Also plot
  n episodes per frame (it shrinks at the window edges when runs end).
* **Head motion.** Drop an episode if any TR of its window is censored
  (FD > 0.5 mm where FD exists; see §5 per cohort). Report how many were dropped.
* **Normalisation.** Same cleaning as stage 1 of DecomposingfMRI (confounds
  strategy per cohort config), then z-score each voxel/vertex within run and
  participant; average episodes within participant first, then across
  participants (participants weigh equally).
* **Time grid.** Cohorts differ in TR; resample each participant's
  event-locked series to a common grid (e.g. 0.5 s) before pooling, or keep
  cohorts separate. Video frames may be interpolated for smoothness, but the
  plot must mark the real samples.
* **Transitions** (optional, later): the same averaging locked on A→B switches,
  for the frequent transitions of manuscript Fig. 2b.

## 3. Algorithm sketch (streaming, one run at a time)

```
for run in runs(cohort):                          # one array task per shard of runs
    Y   = load_bold(run)                           # (T, V) voxels in mask, or vertices
    Y   = clean(Y, confounds, cfg)                 # identical to stage 1
    Y   = zscore(Y, axis=0)
    lab = state_per_TR(run)                        # from latents parquet, aligned to volumes
    bad = censored_per_TR(run)
    for ev in events(lab, mode):                   # (state, anchor_TR, length)
        idx = anchor + lags
        if any(bad[idx]) or out_of_run(idx): skip
        S[state, sub] += Y[idx];  N[state, sub] += 1
        IN[state, sub] += (lab[idx] == state)      # for the occupancy curve
write per-subject sums (npz/zarr) -> merge job -> mean maps (state, lag, V)
render: one PNG per frame (cortex 4 views + subcortex) + curve -> mp4 (ffmpeg)
```

Memory is (n_states × n_lags × V) floats per task: with 8 states, 20 lags and
~200k MNI 2 mm voxels ≈ 128 MB in float32. Fine.

## 4. Inputs from DecomposingfMRI

* **Final state model:** `ATLAS = "yeo7"`, `WINDOW_S = -1` (per-TR frames),
  `STATES = "ThresholdCluster_umap3_8"` (8 states). Fitted on the TRAIN
  cohorts `ds002837` (NNDb) and `cneuromod`; Cam-CAN and HCP are projected.
* **Per-TR labels:** stage-3 latents, one parquet per (cohort, task):
  `fmri_decomposition.io.latents_cells(output_root, "yeo7", -1)` →
  `{(cohort, task): .../cohort=X/task=Y/data.parquet}`; state columns match
  `ThresholdCluster_umap3_8*`. Check (inventory) which column gives the
  volume index: censored frames may be absent rows, so rows ≠ volumes.
* **State names** (manuscript): vision, language & music, social cognition,
  emotion, reasoning, cognitive attention, action execution, soma cognition.
  Mapping state id → name is in notebook 05 (`STATE_LABELS = "name"`).
* **Censor decisions:** stage 2.5, `fmri_decomposition.io.censor_root(output_root)`
  → `policy=<name>/cohort=<c>/...parquet`; policy used: `config/censor/motion.yaml`.

## 5. Cohorts (from config/*.yaml; verify with the inventory)

| cohort | role | TR (s) | preprocessing | space | frame motion |
|---|---|---|---|---|---|
| ds002837 (NNDb, 86 subj, 10 films) | train | 1.0 | AFNI, nuisance already regressed | MNI152NLin2009cAsym | **no frame-level censoring possible**: the censor/regressor .1D files are on a different timeline from the derivative BOLD (offset unrecoverable; see the config comment). Only subject-level gating |
| cneuromod (5 subj, 24 Friends episodes) | train | 1.49 | fMRIPrep, 24HMP | MNI152NLin2009cAsym | FD from confounds TSV, threshold 0.5 mm |
| camcan (movie 2.47, rest 1.97) | projected | 2.47 / 1.97 | fMRIPrep (ours), 24HMP | MNI152NLin2009cAsym | FD, 0.5 mm |
| hcp7t | projected | 1.0 | HCP minimal + FIX | MNI152NLin6Asym | none by design |

Consequence for the owner's "remove motion instants": it is possible for
CNeuroMod and Cam-CAN, not for NNDb. Options: CNeuroMod only (5 subjects but
hours of data each, TR 1.49), CNeuroMod + Cam-CAN movie, or NNDb with
subject-level gating only. Decide after the inventory.

Vertex-level data: needed for the cortical look. If fMRIPrep surface outputs
(`*space-fsaverage*_bold.func.gii` or fsLR `dtseries`) exist, use them;
otherwise project the volume with `nilearn.surface.vol_to_surf` (pial/white
ribbon) onto fsaverage6. Subcortex: voxel slices, or subcortical meshes painted
voxel-wise in the style of Tian et al. 2020, Nat Neurosci
(doi:10.1038/s41593-020-00711-6).

## 6. Environment

* Cluster: Digital Research Alliance of Canada (nibi), SLURM account
  `rpp-aevans-ab`. Project tree `/project/6008063/tamires/`; repo checkout
  `/project/6008063/tamires/DecomposingfMRI`; cohorts under
  `/project/6008063/tamires/cohorts/`; outputs under
  `/project/6008063/tamires/DecomposingfMRI/outputs`.
* Python runs in Apptainer images: `FMRIDECOMP_SIF=/project/6008063/tamires/singularity/fmri_decomp.sif`
  (stages 1–3, has nibabel/nilearn) and `fmri_decomp_stage45.sif`; binds
  `/project,/scratch,/home`. Per-user settings in `slurm/env.sh`
  (copy of `slurm/env.sh.example`, gitignored). Every sbatch sources it.
  Login nodes' bare `python` has none of the dependencies.
* Rendering needs ffmpeg (check `module avail ffmpeg`, or imageio-ffmpeg in a
  venv) and an offscreen backend (matplotlib Agg works with nilearn's
  `plot_surf`; pyvista needs OSMesa/EGL).
* Heavy I/O: write intermediates to `/scratch`, not `/project`.
* The Claude cloud session cannot reach the cluster; the owner runs jobs and
  sends logs back.

## 7. First steps

1. Owner: `sbatch tools/state_video/find_data.sbatch` from the DecomposingfMRI
   checkout; send `slurm_logs/state_video_inventory_<id>.out`.
2. Owner: create the empty repo on GitHub; the session attaches it.
3. Choose cohort(s) from the inventory (§5).
4. Export an events table from DecomposingfMRI
   (cohort, sub, task, run, onset_tr, n_tr, state, censored mask ref).
5. Build the accumulator (one sbatch array over runs) + merge + renderer;
   mock-up one state at low resolution first.

## 8. Owner preferences that apply

* Explanations in Portuguese; manuscript text in concise Nature style.
* Show text/figure changes before applying them to the manuscript; mock-ups in
  chat only, then deleted.
* Multi-panel figures: one font size for all text in the final figure, exposed
  as a single FONTSIZE parameter defined at a reference width and scaled with
  the figure width; stacked panels with the same width.
* Parameters user-friendly, grouped and commented.
* AWS keys only via `aws configure`, never in scripts or chat.
