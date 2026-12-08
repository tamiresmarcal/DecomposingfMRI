"""model_marks with red_by="delta_shap": the features that most separate cases from controls in the
model's SHAP, and their share of the predicted gap (synthetic, no data)."""
import types

import numpy as np
import pandas as pd
import pytest

from fmri_decomposition.supervised_model import hads as ht


def _study(red_by, label, n_red=2):
    K = 2
    cfg = ht.Settings()
    cfg.tasks, cfg.targets = ["rest"], ["anxiety"]
    cfg.red_by, cfg.label, cfg.n_red = red_by, label, n_red
    cfg.min_d, cfg.min_pp, cfg.highlight_top, cfg.stable_min = 0.2, 0.5, "all", None
    st = object.__new__(ht.Study)
    st.cfg = cfg
    subs = [f"s{i}" for i in range(6)]
    # anxiety band: 3 cases (1), 3 Normal (0)
    d = pd.DataFrame({"sub": subs, "anxiety": [1, 1, 1, 0, 0, 0], "n_transitions": 10.0,
                      "0->0": .4, "0->1": .1, "1->0": .1, "1->1": .4, "occ_0": [.6, .6, .6, .4, .4, .4],
                      "occ_1": [.4, .4, .4, .6, .6, .6]})
    st.table = lambda space, task: d
    st.groups = lambda dd: {"Normal": (dd["anxiety"] == 0).to_numpy(), "anxiety": (dd["anxiety"] >= 1).to_numpy()}
    st.load_set = lambda space, task: d

    def matrix(space, task, lab, arm, t=None):
        st._last_subs = np.array(subs)
    st.matrix = matrix
    names = ["Age", "0->1", "1->0", "occ_0"]
    blocks = ["covariates", "cells", "cells", "occupancy"]
    S = np.array([[.1, .5, 0, .2]] * 3 + [[-.1, -.5, 0, -.1]] * 3)      # cases - controls: .2, 1, 0, .3
    deep = {("rest", "anxiety"): dict(X=np.zeros((6, 4)), S=S, names=names, blocks=blocks,
                                      by_seed=np.abs(S).mean(0)[None, :].repeat(2, 0))}
    T = np.array([[.8, .2], [.2, .8]])
    pooled = {("rest", "anxiety"): (T, np.array([.6, .4]), 3), ("rest", "Normal"): (T, np.array([.4, .6]), 3)}
    return st, deep, pooled


def test_delta_shap_picks_the_largest_gap_and_its_share():
    st, deep, pooled = _study("delta_shap", "share_of_gap")
    m = st.model_marks(dict(K=2), deep, pooled)
    hit = m[m["hit"]]
    assert list(hit["variable"]) == ["0->1", "occ_0"]                       # |dSHAP| 1.0 then .3 (graph only)
    assert hit["delta_shap"].tolist() == pytest.approx([1.0, .3])
    assert hit["share_of_gap"].tolist() == pytest.approx([1.0 / 1.5, .3 / 1.5])   # gap = .2 + 1 + 0 + .3
    assert list(hit["note"]) == ["+67%", "+20%"]


def test_red_rule_says_what_is_red():
    st, _, _ = _study("delta_shap", "share_of_gap", n_red=5)
    assert "largest |ΔSHAP|" in ht.red_rule(st.cfg) and "share of the predicted group gap" in ht.red_rule(st.cfg)
