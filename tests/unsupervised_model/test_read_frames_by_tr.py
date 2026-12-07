"""state maps of a cohort whose tasks have different TRs (Cam-CAN): read task by task."""
import numpy as np
import pandas as pd
import pytest

from fmri_decomposition.unsupervised_model.contextualization import correlations as sc


def test_falls_back_to_one_read_per_task(monkeypatch):
    calls = []

    def fake(root, atlas, cohort, feats, band, zscore, kept, task=None):
        calls.append(task)
        if task is None:
            raise SystemExit("cohort=camcan at atlas=harvardoxford holds more than one TR -- ...")
        subs = sorted(s for t, s in kept)
        ident = pd.DataFrame({"task": [task] * len(subs), "sub": subs, "window_id": range(len(subs))})
        return ident, np.full((len(subs), 3), 1.0 if task == "Rest" else 2.0), []

    monkeypatch.setattr(sc, "_read_frames", fake)
    kept = {("Rest", "A"), ("Movie", "A"), ("Movie", "B")}
    ident, X, dropped = sc._read_frames_by_tr("r", "ho", "camcan", ["f"] * 3, None, True, kept,
                                              ["Movie", "Rest"])
    assert calls == [None, "Movie", "Rest"]
    assert len(ident) == 3 and X.shape == (3, 3) and dropped == []
    assert set(zip(ident["task"], ident["sub"])) == kept


def test_one_tr_reads_once(monkeypatch):
    calls = []

    def fake(*a, task=None, **k):
        calls.append(task)
        return pd.DataFrame({"task": ["m"], "sub": ["A"], "window_id": [0]}), np.zeros((1, 2)), []

    monkeypatch.setattr(sc, "_read_frames", fake)
    sc._read_frames_by_tr("r", "ho", "hcp", ["f"] * 2, None, True, {("m", "A")}, ["m"])
    assert calls == [None]


def test_other_errors_are_not_swallowed(monkeypatch):
    def fake(*a, **k):
        raise SystemExit("no activation shards")
    monkeypatch.setattr(sc, "_read_frames", fake)
    with pytest.raises(SystemExit, match="no activation shards"):
        sc._read_frames_by_tr("r", "ho", "c", [], None, True, set(), [])
