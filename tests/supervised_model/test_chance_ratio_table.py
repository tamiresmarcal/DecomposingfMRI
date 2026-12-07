"""model_marks' chance ratios per participant match Figure 2's chance_ratio (synthetic, no data)."""
import numpy as np
import pandas as pd

from fmri_decomposition.figures import cohorts as cp
from fmri_decomposition.supervised_model import hads as ht


def test_chance_ratio_table_matches_figure2():
    K = 3
    T = np.array([[.6, .35, .05], [.2, .6, .2], [.2, .2, .6]])
    o = np.array([.5, .3, .2])
    t = pd.DataFrame([{**{f"{i}->{j}": T[i, j] for i in range(K) for j in range(K)},
                       **{f"occ_{k}": o[k] for k in range(K)}}])
    r = ht.chance_ratio_table(t, K)
    got = np.array([r[f"{i}->{j}"].iloc[0] for i in range(K) for j in range(K)]).reshape(K, K)
    assert np.allclose(got, cp.chance_ratio(T, o))
    assert list(r["occ_0"]) == [.5]                       # occupancy left as it is


def test_chance_ratio_table_undefined_is_nan():
    t = pd.DataFrame([{"0->0": 1.0, "0->1": 0.0, "1->0": .5, "1->1": .5, "occ_0": 1.0, "occ_1": 0.0}])
    r = ht.chance_ratio_table(t, 2)
    assert np.isnan(r["0->1"].iloc[0]) and np.isnan(r["1->1"].iloc[0])
