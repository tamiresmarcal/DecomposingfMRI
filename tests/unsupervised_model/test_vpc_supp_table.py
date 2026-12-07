"""Supplementary VPC table: class, order, means and the LaTeX it writes (synthetic, no data)."""
import numpy as np
import pandas as pd
import pytest

from fmri_decomposition.figures import cohorts as cp


def _tab():
    rows = [  # variable, family, VPC task, VPC person
        ("switch_rate", "dynamics", .11, .36),
        ("mean_dwell_s", "dynamics", .04, .35),
        ("occ_4", "occupancy", .10, .15),
        ("occ_6", "occupancy", .08, .00),
        ("occ_0", "occupancy", .05, .22),
        ("occupancy_fit", "occupancy", .45, .10),       # dropped: no longer reported
        ("0->0", "transitions", .02, .01),
        ("0->1", "transitions", .40, .02),
        ("1->0", "transitions", .01, .02),
    ]
    t = pd.DataFrame(rows, columns=["variable", "family", "VPC task", "VPC person"])
    for k in ("task", "person"):
        t[f"{k}_lo"], t[f"{k}_hi"] = t[f"VPC {k}"] - .01, t[f"VPC {k}"] + .01
    return t


def _means():
    m = pd.Series({"switch_rate": .3, "mean_dwell_s": 9.87, "occ_4": .12, "occ_6": .2, "occ_0": .15})
    T = np.array([[.7, .3], [.5, .5]])
    return m, T


@pytest.mark.parametrize("a, b, want", [(.02, .01, "invariant"), (.02, .3, "person-specific"),
                                        (.4, .02, "task-specific"), (.1, .3, "person- and task-specific"),
                                        (.06, .06, "person- and task-specific")])
def test_vpc_class(a, b, want):
    assert cp.vpc_class(a, b, .06) == want


def test_guides_true_is_the_default_pair():
    assert cp._guides(True) == (.01, .06) and cp._guides(None) == (.01, .06)
    assert cp._guides((.02, .1)) == (.02, .1)


def test_rows_order_means_and_drop():
    m, T = _means()
    r = cp.vpc_supp_rows(_tab(), m, T, .06)
    assert "occupancy_fit" not in set(r["variable"])
    assert list(r["family"].drop_duplicates()) == ["dynamics", "occupancy", "transitions"]
    # within a family: class order, then mean (largest first)
    occ = r[r["family"] == "occupancy"]
    assert list(occ["variable"]) == ["occ_0", "occ_6", "occ_4"]        # participant, task, both
    tr = r[r["family"] == "transitions"]
    assert list(tr["variable"]) == ["0->0", "1->0", "0->1"]            # shared (.7, .5), task
    assert tr.set_index("variable").loc["0->1", "mean"] == pytest.approx(.3)


def test_tex_has_every_row_and_compiles_shape():
    m, T = _means()
    r = cp.vpc_supp_rows(_tab(), m, T, .06)
    tex = cp.vpc_supp_tex(r, .06)
    body = [l for l in tex.splitlines() if l.endswith(r"\\") and "&" in l and "Property" not in l]
    assert len(body) == len(r)
    assert tex.count(r"\midrule") == 3                                # header + between the 3 measures
    assert r"\label{tab:vpc}" in tex and r"\begin{adjustbox}" in tex
    assert "9.9" in tex                                                # mean dwell, one decimal
    assert all(l.count("&") == 5 for l in body)
    assert body[0].startswith("Dynamic metrics & ") and body[1].startswith(" & ")


def test_reference_edges_filter():
    T = np.array([[.70, .20, .10], [.05, .80, .15], [.30, .02, .68]])
    edges = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
    assert cp.reference_edges(T, edges) == sorted(edges)
    assert cp.reference_edges(T, edges, p_min=.15) == [(0, 1), (1, 2), (2, 0)]
    assert cp.reference_edges(T, edges, p_max=.10) == [(0, 2), (1, 0), (2, 1)]
    assert cp.reference_edges(T, edges, p_min=.1, p_max=.2) == [(0, 1), (0, 2), (1, 2)]


def test_degenerate_ci_and_names():
    assert cp._supp_ci(.42, .42, .42) == r"0.42$^{\dagger}$"
    assert cp._supp_ci(.01, 0., 1.) == r"0.01$^{\dagger}$"
    assert cp._supp_ci(.36, .30, .41) == "0.36 [0.30, 0.41]"


def test_transition_structure_left_out():
    m, T = _means()
    tab = pd.concat([_tab(), pd.DataFrame([dict(variable="transition_fit", family="transitions",
                                                **{"VPC task": .05, "VPC person": .38})])],
                    ignore_index=True)
    r = cp.vpc_supp_rows(tab, m, T, .06)
    assert "transition_fit" not in set(r["variable"])                  # no longer in the table


def test_tex_with_sd():
    m, T = _means()
    sds = pd.Series({"switch_rate": .08, "mean_dwell_s": 3.21, "occ_4": .05, "0->1": .12})
    r = cp.vpc_supp_rows(_tab(), m, T, .06, sds=sds)
    tex = cp.vpc_supp_tex(r, .06, sd=True)
    assert "Mean (s.d.)" in tex and "0.30 (0.08)" in tex and "9.9 (3.2)" in tex
    assert "0.30 (0.12)" in tex                                         # transition 0->1: mean .3, s.d. .12
    assert "Mean (s.d.)" not in cp.vpc_supp_tex(r, .06)                 # off by default


def test_reference_sds_equal_cohort_weight():
    import types
    K = 2
    cells = [f"{a}->{b}" for a in range(K) for b in range(K)]
    a = pd.DataFrame({"x": [1., 3.], "0->0": [3, 1], "0->1": [1, 3], "1->0": [1, 1], "1->1": [1, 1]})
    b = pd.DataFrame({"x": [0., 0., 0.], "0->0": [1, 1, 1], "0->1": [1, 1, 1], "1->0": [2, 2, 2],
                      "1->1": [2, 2, 2]})
    co = types.SimpleNamespace(cfg=types.SimpleNamespace(K=K), cells=cells,
                               groups=lambda by, tasks: {"a": a, "b": b})
    sd = cp.reference_sds(co)
    assert sd["x"] == pytest.approx(np.std([1, 3], ddof=1) / 2)          # cohort b has s.d. 0
    assert sd["0->1"] == pytest.approx(np.std([.25, .75], ddof=1) / 2)   # p(j|i), not counts


def test_frequent_rare_edges():
    T = np.array([[.70, .25, .05], [.005, .80, .195], [.01, .30, .69]])
    (hi, _), (lo, _) = cp.frequent_rare_edges(T, p_high=.2, p_low=.01)
    assert hi == [(0, 1), (2, 1)] and lo == [(1, 0), (2, 0)]       # arrows i != j; loops apart


def test_frequent_rare_include_loops():
    T = np.array([[.70, .25, .05], [.005, .80, .195], [.01, .30, .69]])
    (hi, hl), (lo, ll) = cp.frequent_rare_edges(T, p_high=.2, p_low=.01)
    assert list(hl) == [True, True, True] and list(ll) == [False, False, False]


def test_chance_marks_both_directions():
    T = np.array([[.6, .35, .05], [.2, .6, .2], [.2, .2, .6]])
    o = np.array([1 / 3] * 3)
    pref, avoid = cp.chance_marks({"a": (T, o)}, 1.2)   # row 1 sits at chance (ratio 1)
    assert pref[0, 1] and avoid[0, 2] and not pref[1, 0] and not avoid[1, 0]


def test_share_edges_counts_as_a_share():
    from fmri_decomposition.figures import hads as hp
    T = np.array([[.6, .3, .1], [.2, .7, .1], [.05, .05, .9]])
    assert hp.share_edges(T, np.array([.4, .4, .2]), .5) == {(0, 1), (1, 0)}
    assert len(hp.share_edges(T, np.array([.4, .4, .2]), 1.0)) == 6


def test_chance_ratio_loops():
    T = np.array([[.6, .35, .05], [.2, .6, .2], [.2, .2, .6]])
    o = np.array([.5, .3, .2])
    R = cp.chance_ratio(T, o)
    assert R[0, 0] == pytest.approx(.6 / .5) and R[2, 2] == pytest.approx(3.)   # stay vs occupancy
    assert np.isnan(cp.chance_ratio(T, o, loops=False)[0, 0])
    pref, avoid = cp.chance_marks({"a": (T, o)}, 1.0)
    assert pref[2, 2] and pref[0, 0]                                  # held longer than the size predicts
