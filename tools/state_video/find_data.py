#!/usr/bin/env python3
"""Inventory of what a brain-state video needs, per cohort, on the cluster.

Read-only. Prints, for every cohort config:
  * the BOLD files the pipeline reads (volume, MNI) and whether surface
    versions exist next to them (fsaverage*.func.gii, fsLR *.dtseries.nii);
  * brain masks, confounds, censor files, the TR in the header;
  * the per-TR state labels (latents parquet): path, columns, rows;
  * the censor decisions (stage 2.5).

    python tools/state_video/find_data.py config/*.yaml \
        --atlas yeo7 --window-s -1 --states ThresholdCluster_umap3_8 > inventory.txt

Send inventory.txt back; nothing is written anywhere else.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repo, for fmri_decomposition

SURF_PATTERNS = ["**/*space-fsaverage*_bold.func.gii", "**/*hemi-*_bold.func.gii",
                 "**/*space-fsLR*_bold.dtseries.nii", "**/*.dtseries.nii"]
VOL_EXTRA = ["**/*desc-brain_mask.nii.gz", "**/*_desc-confounds_timeseries.tsv",
             "**/*censor*.1D", "**/*motion*.1D"]


def head(paths, n=3):
    return "\n".join(f"      {p}" for p in sorted(paths)[:n]) or "      (none)"


def count_glob(root: Path, pattern: str, limit: int = 200000):
    out = []
    for p in glob.iglob(str(root / pattern), recursive=True):
        out.append(p)
        if len(out) >= limit:
            break
    return out


def tr_of(path: str):
    try:
        import nibabel as nib
        img = nib.load(path)
        z = img.header.get_zooms()
        return img.shape, (z[3] if len(z) > 3 else None)
    except Exception as e:                                        # noqa: BLE001
        return None, f"unreadable: {e}"


def cohort_report(cfg_path: str) -> dict:
    import yaml
    raw = yaml.safe_load(open(cfg_path)) or {}
    root = Path(raw.get("derivatives_root", ""))
    disc = raw.get("discovery", {}) or {}
    conf = raw.get("confounds", {}) or {}
    bold_glob = disc.get("bold_glob", "sub-*/func/*_bold.nii.gz")
    print(f"\n==================== {cfg_path}")
    print(f"  cohort={raw.get('cohort')}  tr={raw.get('tr')}  tr_by_task={raw.get('tr_by_task')}"
          f"  space={raw.get('space')}")
    print(f"  derivatives_root={root}  exists={root.is_dir()}")
    print(f"  output_root={raw.get('output_root')}")
    print(f"  filtering={raw.get('filtering')}  smoothing_fwhm={raw.get('smoothing_fwhm')}")
    print(f"  confounds: format={conf.get('format')} strategy={conf.get('strategy')} "
          f"fd_threshold={conf.get('fd_threshold')}")
    if not root.is_dir():
        return raw
    bold = count_glob(root, bold_glob)
    tasks = Counter(Path(b).name.split("task-")[1].split("_")[0] for b in bold if "task-" in b)
    print(f"  BOLD ({bold_glob}): {len(bold)} files; tasks: {dict(tasks)}")
    print(head(bold))
    if bold:
        shape, tr = tr_of(sorted(bold)[0])
        print(f"    first file shape={shape} header TR={tr}  "
              f"size={os.path.getsize(sorted(bold)[0]) / 1e6:.0f} MB")
        total = sum(os.path.getsize(b) for b in bold[:2000]) / 1e9
        print(f"    disk (first {min(len(bold), 2000)} files): {total:.1f} GB")
    for pat in SURF_PATTERNS + VOL_EXTRA:
        hits = count_glob(root, pat, limit=5000)
        print(f"  {pat}: {len(hits)}{'+' if len(hits) >= 5000 else ''}")
        if hits:
            print(head(hits, 2))
    for k in ("confounds_glob", "censor_glob", "motion_glob"):
        if conf.get(k):
            hits = count_glob(root, "**/" + conf[k], limit=5000)
            print(f"  {k}={conf[k]}: {len(hits)}")
    if disc.get("mask_glob"):
        print(f"  mask_glob={disc['mask_glob']}: {len(count_glob(root, disc['mask_glob']))}")
    return raw


def outputs_report(output_root: Path, atlas: str, window_s, states: str | None):
    print(f"\n==================== outputs under {output_root}")
    try:
        from fmri_decomposition.io import censor_root, latents_cells
    except Exception as e:                                        # noqa: BLE001
        print(f"  cannot import fmri_decomposition ({e}); run inside the SIF")
        return
    import pyarrow.parquet as pq
    cells = latents_cells(output_root, atlas, window_s)
    print(f"  latents cells ({atlas}, window_s={window_s}): {len(cells)}")
    for (coh, task), f in sorted(cells.items()):
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        state_cols = [n for n in names if states and n.startswith(states)] or \
                     [n for n in names if "umap3" in n or "HMM" in n][:6]
        other = [n for n in names if n not in state_cols][:25]
        print(f"  - {coh}/{task}: {f}\n      rows={pf.metadata.num_rows}  "
              f"state cols={state_cols}\n      other cols={other}")
        md = pf.schema_arrow.metadata or {}
        keys = [k.decode() for k in md][:15]
        print(f"      metadata keys={keys}")
    first = next(iter(sorted(cells.values())), None)
    if first is not None:
        import pandas as pd
        cols = [c for c in pq.ParquetFile(first).schema_arrow.names
                if not c.startswith(("pc", "umap", "raw"))][:20]
        print("  first rows of", first)
        print(pd.read_parquet(first, columns=cols).head(8).to_string())
    c = censor_root(output_root)
    print(f"\n  censor root: {c}  exists={c.is_dir()}")
    if c.is_dir():
        for p in sorted(c.glob("policy=*/cohort=*"))[:40]:
            print(f"    {p.relative_to(c)}: {[q.name for q in p.rglob('*.parquet')][:4]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--atlas", default="yeo7")
    ap.add_argument("--window-s", type=float, default=-1)
    ap.add_argument("--states", default="ThresholdCluster_umap3_8")
    a = ap.parse_args(argv)
    roots = set()
    for c in a.configs:
        try:
            raw = cohort_report(c)
            if raw.get("output_root"):
                roots.add(Path(raw["output_root"]))
        except Exception as e:                                    # noqa: BLE001
            print(f"  ERROR reading {c}: {e}")
    ws = int(a.window_s) if float(a.window_s).is_integer() else a.window_s
    for r in sorted(roots):
        outputs_report(r, a.atlas, ws, a.states)
    print("\n  nilearn/templateflow caches:", os.environ.get("NILEARN_DATA"),
          os.environ.get("TEMPLATEFLOW_HOME"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
