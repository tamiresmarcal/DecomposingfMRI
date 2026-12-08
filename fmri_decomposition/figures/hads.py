"""Figures of 10_hads_report.ipynb, drawn from the tables of supervised_model.hads.

Every function takes a table and the Settings (`cfg`) and draws one figure; nothing here
computes a statistic. The state diagram's rules (sizes, label placement) are in `diagram`.
"""
import dataclasses
import re
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Patch

INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#a3a29d", "#fcfcfb"
RED, BLUE, GREY, NODE = "#e34948", "#2a78d6", "#a3a29d", "#ecebe7"
BLOCK_COLOUR = {"covariates": "#a3a29d", "cells": "#2a78d6", "occupancy": "#eb6834", "dynamics": "#1baf7a"}
BLOCK_MARKER = {"cells": "o", "occupancy": "s", "dynamics": "^"}
TREE_COLOUR = {"bstm": "#2a78d6", "fcm": "#eb6834"}
TASK_COLOURS, TASK_MARKERS = ["#1baf7a", "#6250d6"], ["o", "D"]
# 8 validated hues, then two neutrals for slots 9-10; the marker shape is the second encoding
SET_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
               "#008300", "#6250d6", "#e34948", "#52514e", "#8c6d4f"]
SET_MARKERS = ["o", "s", "^", "D", "v"]
RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",     # sequential blue, light -> dark,
        "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]     # for the ordered axes
ORDERED = {"window": "window_s", "K": "K"}
UP, DOWN = "#e34948", "#2a78d6"
VALUE_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("value", [DOWN, "#c3c2bd", UP])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.titlesize": 11,
    "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "font.size": 9, "legend.frameon": False})


def save(fig, name, cfg):
    if cfg.save_dir:
        Path(cfg.save_dir).mkdir(parents=True, exist_ok=True)
        for ext in ("png", "svg"):
            fig.savefig(Path(cfg.save_dir) / f"{name}.{ext}", dpi=200, bbox_inches="tight")

def rule(v, cfg, alpha=None, fc_line=None, xlim=None):
    """The pass rule at figure time: p_fdr is already BH, so a new alpha or fc_line (0 = off) only
    re-marks the points, with no recomputing. Returns (v with a new `hit`, cfg with the new values)."""
    new = {k: x for k, x in dict(alpha=alpha, fc_line=fc_line, xlim=xlim).items() if x is not None}
    if not new:
        return v, cfg
    cfg = dataclasses.replace(cfg, **new)
    return v.assign(hit=(v["p_fdr"] < cfg.alpha) & (v["x"].abs() >= (cfg.fc_line or 0))), cfg

def _size(cfg, w, h):
    """A figure size, grown by cfg.fig_scale so the larger fonts (cfg.font_scale) still fit."""
    return (w * cfg.fig_scale, h * cfg.fig_scale)

# what the figures call things; every other lowercase word starts with a capital (pretty)
NAMES = {"bstm": "BS Model", "fcm": "FC Model", "cells": "Brain States Transitions",
         "occupancy": "Brain States Occupancy", "dynamics": "Brain States Dynamics",
         "hgb": "HGB", "lgbm": "LGBM", "fdr": "FDR", "shap": "SHAP", "cv": "CV", "hads": "HADS", "sd": "SD"}
KEEP = {"vs", "pp", "s", "bits", "x", "p", "n", "i", "j", "stay"}         # units and symbols stay as they are
_WORD = re.compile(r"(?<![\w\[])([a-z][a-z]*)(?![\w])")

def pretty(text):
    """A figure's text with the report's names: bstm -> BS Model, cells -> Brain States Transitions, ...,
    and every other plain lowercase word capitalised. Variable names (switch_rate), set names
    (HMM1_pca3_8), arm options ([cond]) and math ($...$) are left alone."""
    if not text or "$" in text:
        return text
    return _WORD.sub(lambda m: m[1] if m[1] in KEEP else NAMES.get(m[1], m[1].capitalize()), text)

def layout(fig, cfg, **kw):
    """Every text of the figure through pretty() and x cfg.font_scale (but those drawn already
    scaled, gid "scaled"), then tight_layout(**kw), so the layout makes room for the larger text."""
    for ax in fig.axes:                                       # named ticks are re-made by their formatter
        for axis in (ax.xaxis, ax.yaxis):
            f = axis.get_major_formatter()
            if isinstance(f, (matplotlib.ticker.FixedFormatter, matplotlib.ticker.FuncFormatter)):
                axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, pos, f=f: pretty(f(x, pos))))
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_gid() != "verbatim":                         # gid "verbatim": the text as written
            t.set_text(pretty(t.get_text()))
        if t.get_gid() != "scaled":
            t.set_fontsize(t.get_fontsize() * cfg.font_scale)
    fig.tight_layout(**kw)

def _panels(cfg):
    return [(t, lab) for t in cfg.tasks for lab in cfg.targets]


# ------------------------------------------------------------------------ volcanos ---
def label_points(ax, v, name, cfg, rows=None):
    """Name every passing point (or `rows`; or the label_top smallest p if none) in a column right
    of the panel, top to bottom in the points' order, with a thin line to each: names never overlap."""
    t = v[v["hit"]].nsmallest(cfg.label_max, "p") if rows is None else rows
    t = (t if len(t) else v.nsmallest(cfg.label_top, "p")).copy()
    if t.empty:
        return
    t["y"] = -np.log10(t["p"])
    lo, hi = ax.get_ylim()
    t["f"] = ((t["y"] - lo) / (hi - lo)).clip(0, 1)             # height as a fraction of the panel
    t = t.sort_values("f", ascending=False)
    gap = min(.035 * cfg.font_scale / cfg.fig_scale, .98 / len(t))
    pos, cur = [], 1.0
    for f in t["f"]:                                           # as close to the point as the one above allows
        cur = min(f, cur - gap) if pos else min(f, 1.0)
        pos.append(cur)
    floor = 0.0                                                # second pass, bottom-up: nothing below 0
    for i in range(len(pos) - 1, -1, -1):
        pos[i] = max(pos[i], floor)
        floor = pos[i] + gap
    for r, yl in zip(t.itertuples(), pos):
        ax.annotate(name(r), (r.x, r.y), xytext=(1.02, yl), textcoords="axes fraction",
                    fontsize=6.5, color=INK2, va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", lw=.4, color=MUTED, shrinkA=0, shrinkB=2, relpos=(0, .5)))

def _cuts(ax, v, cfg):
    """p = 0.05 (dotted), the FDR cut (dashed), the effect-size cut (dashed verticals), a fixed x range."""
    ax.axhline(-np.log10(.05), color=MUTED, ls=":", lw=.8)
    fdr = v["p_fdr"] < cfg.alpha
    if fdr.any():                                              # the FDR cut itself, whatever the effect size
        ax.axhline(-np.log10(v.loc[fdr, "p"].max()), color=INK2, ls="--", lw=.8)
    ax.axvline(0, color=MUTED, lw=.6)
    for side in (-1, 1) if cfg.fc_line else ():
        ax.axvline(side * cfg.fc_line, color=INK2, ls="--", lw=.8)
    lim = cfg.xlim or 1.08 * max(v["x"].abs().max(), 1.1 * (cfg.fc_line or 0))
    ax.set_xlim(-lim, lim)
    out = int((v["x"].abs() > lim).sum())
    if out:                                                    # beyond a fixed xlim: say so, do not hide it
        ax.text(.99, .01, f"{out} beyond ±{lim:g}", transform=ax.transAxes, ha="right", fontsize=7, color=INK2)

def volcano_panel(ax, v, cfg):
    """One set's variables: colour = variable type, outlined = passes. Named: every dynamics
    variable, whatever its p, then the most significant passing ones up to label_max."""
    y = -np.log10(v["p"])
    for block, m in BLOCK_MARKER.items():
        h, c = v["block"] == block, BLOCK_COLOUR[block]
        ax.scatter(v["x"][h & ~v["hit"]], y[h & ~v["hit"]], s=16, marker=m, color=c, alpha=.35, lw=0)
        ax.scatter(v["x"][h & v["hit"]], y[h & v["hit"]], s=40, marker=m, color=c, edgecolor=INK, lw=.6)
    _cuts(ax, v, cfg)
    dyn = v[v["block"] == "dynamics"]
    named = pd.concat([dyn, v[v["hit"] & (v["block"] != "dynamics")].nsmallest(max(cfg.label_max - len(dyn), 0), "p")])
    label_points(ax, v, lambda t: t.variable, cfg, rows=named)
    n = f"n={int(v['n_group'].iloc[0])} vs {int(v['n_normal'].iloc[0])}" if "n_group" in v else f"n={int(v['n'].median())}"
    ax.set_title(f"{v['task'].iloc[0]} · {v['phenotype'].iloc[0]}   ({int(v['hit'].sum())} / {len(v)} {cfg.pass_text}, {n})",
                 fontsize=10)

def fig_volcanos(v, cfg, title, name, xlabel, alpha=None, fc_line=None, xlim=None):
    """One panel per (task, phenotype) of v: rows = tasks, columns = phenotypes.
    alpha / fc_line / xlim change the rule or the x range for this figure only."""
    v, cfg = rule(v, cfg, alpha, fc_line, xlim)
    rows, cols = list(dict.fromkeys(v["task"])), list(dict.fromkeys(v["phenotype"]))
    fig, axes = plt.subplots(len(rows), len(cols), squeeze=False, figsize=_size(cfg, 8.5 * len(cols), 5.6 * len(rows) + .6))
    for (i, t), (j, lab) in ((a, b) for a in enumerate(rows) for b in enumerate(cols)):
        volcano_panel(axes[i, j], v[(v["task"] == t) & (v["phenotype"] == lab)], cfg)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$-\log_{10}$ p")
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    fig.legend(handles=[Line2D([], [], ls="none", marker=m, ms=6, color=BLOCK_COLOUR[b], label=b)
                        for b, m in BLOCK_MARKER.items()] +
                       [Line2D([], [], ls="none", marker="o", ms=7, mfc=INK2, mec=INK, label=f"outlined = {cfg.pass_text}")],
               loc="lower center", ncol=4, fontsize=7.5)
    fig.suptitle(title, x=.01, ha="left", fontsize=10)
    layout(fig, cfg, rect=(0, .05, 1, .97), w_pad=8)
    save(fig, name, cfg)
    plt.show()

def palette(v, by):
    """{level: colour}: sequential for window and K (they have an order), categorical otherwise."""
    if by == "block":
        return {b: c for b, c in BLOCK_COLOUR.items() if b in set(v["block"])}
    if by in ORDERED:
        lev = v.groupby(by)[ORDERED[by]].first().sort_values().index.tolist()
        idx = np.linspace(0, len(RAMP) - 1, len(lev)).round().astype(int)
        return dict(zip(lev, [RAMP[i] for i in idx]))
    lev = v[by].value_counts().index.tolist()
    return {l: SET_COLOURS[k % len(SET_COLOURS)] for k, l in enumerate(lev)}

def multiverse_panel(ax, v, by, colours, cfg):
    v = v.sample(frac=1, random_state=0)                       # no group always drawn on top
    y, sig, c = -np.log10(v["p"]), v["hit"], v[by].map(colours)
    ax.scatter(v["x"][~sig], y[~sig], s=4, c=c[~sig], alpha=.25, lw=0, rasterized=True)
    ax.scatter(v["x"][sig], y[sig], s=12, c=c[sig], alpha=.95, lw=0, rasterized=True)
    _cuts(ax, v, cfg)
    from fmri_decomposition.figures import state_names as sn
    label_points(ax, v, lambda t: f"{sn.var_label(t.variable)} · {t.set}", cfg)
    ax.set_title(f"{v['task'].iloc[0]} · {v['phenotype'].iloc[0]}   ({int(sig.sum()):,} / {len(v):,} {cfg.pass_text})",
                 fontsize=10)

def _multiverse_legend(fig, colours, cfg, h, ncol=8):
    """Under the title, right-aligned (h = figure height in inches)."""
    fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=6, color=c, label=str(l)) for l, c in colours.items()] +
                       [Line2D([], [], ls="none", label=f"solid = {cfg.pass_text} (FDR over the panel)")],
               loc="upper right", ncol=min(len(colours) + 1, ncol), fontsize=7, bbox_to_anchor=(1, 1 - .3 / h))

def fig_multiverse(multi, cfg, title, name, xlabel, by="block", alpha=None, fc_line=None, xlim=None):
    """One panel per (task, phenotype) in multi, coloured by `by`: "block" (cells, occupancy,
    dynamics), "window", "atlas", "method" or "K"; a list draws one figure per colouring.
    alpha / fc_line / xlim change the rule or the x range for this figure only."""
    multi, cfg = rule(multi, cfg, alpha, fc_line, xlim)
    rows, cols = list(dict.fromkeys(multi["task"])), list(dict.fromkeys(multi["phenotype"]))
    for by in [by] if isinstance(by, str) else by:
        colours = palette(multi, by)
        h = 5.2 * len(rows) + .9
        fig, axes = plt.subplots(len(rows), len(cols), squeeze=False, figsize=_size(cfg, 9.5 * len(cols), h))
        for (i, t), (j, lab) in ((a, b) for a in enumerate(rows) for b in enumerate(cols)):
            multiverse_panel(axes[i, j], multi[(multi["task"] == t) & (multi["phenotype"] == lab)], by, colours, cfg)
        for ax in axes[:, 0]:
            ax.set_ylabel(r"$-\log_{10}$ p")
        for ax in axes[-1]:
            ax.set_xlabel(xlabel)
        _multiverse_legend(fig, colours, cfg, h)
        fig.suptitle(f"{title} · colour = {by}", x=.01, y=1 - .08 / h, va="top", ha="left", fontsize=10, color=INK)
        layout(fig, cfg, h_pad=2.5, rect=(0, 0, 1, 1 - .75 / h))
        save(fig, f"{name}_{by}", cfg)
        plt.show()


# --------------------------------------------------------------------- performance ---
def draw_band(ax, mean, sd, x=None):
    """One model's Age + Sex baseline: dashed mean, ± sd band (full width, or over x = (lo, hi))."""
    lo, hi = x or ax.get_xlim()
    ax.fill_between([lo, hi], mean - sd, mean + sd, color=MUTED, alpha=.18, lw=0)
    ax.plot([lo, hi], [mean] * 2, color=INK2, ls="--", lw=.9)
    ax.axhline(0, color=MUTED, lw=.6)

def _band(base, key):
    """One baseline's (mean, sd), or None when that (phenotype, model) has no row.

    A model can legitimately have NO row for one target: if it predicted the
    same value for every test subject then Spearman is undefined, the score is
    NaN and transfer_tables.drop_degenerate takes the row out. A figure that
    indexes the baseline directly dies there -- on a panel whose honest content
    is "nothing to draw".
    """
    try:
        return tuple(base.loc[key])
    except (KeyError, IndexError):
        return None


def _nothing(ax, what="no scorable row"):
    ax.text(.5, .5, what, transform=ax.transAxes, ha="center", va="center",
            fontsize=8, color=MUTED)


def fig_rankings(rows, cfg, above_both, fallback=None):
    """B1: every row of the four rankings, one block of panels per model over its own baseline.
    above_both(d) -> the rows above their baseline at every task (Study.above_both).
    fallback(d) -> what to colour when NOTHING clears the baseline (Study.above_zero).
    The two are different claims -- beating Age + Sex, and beating chance -- so the panel's
    own caption says which one it is showing, per panel, rather than once in the title."""
    tasks, models = list(cfg.tasks), list(dict.fromkeys(sorted(rows["model"])))
    runs = [(t, tree) for t in tasks for tree in ("bstm", "fcm")]
    origin = dict(zip(tasks, ["o", "D", "s", "^"]))            # which task a winner came from
    both = SET_COLOURS[2:]                                     # blue and orange belong to the winners

    def winners(d, tree):
        t = d[d["tree"] == tree]
        return {task: g.loc[g["mean"].idxmax()] for task, g in t.groupby("task", sort=False)}

    def chosen(d):
        """(entities, what the colour means) -- the fallback is never silent."""
        keep = above_both(d)
        if keep or fallback is None:
            return keep, f"above the baseline at {' AND '.join(tasks)}"
        return fallback(d), (f"NOTHING cleared the baseline; these are above "
                             f"ZERO at {' AND '.join(tasks)} -- better than "
                             f"chance, NOT better than Age + Sex")

    def plot_runs(ax, d):
        if d.empty:                     # this model scored nothing for this target
            ax.set_xlim(-.6, len(runs) - .4)
            ax.set_xticks(range(len(runs)), [f"{tree}\n{task}" for task, tree in runs])
            _nothing(ax)
            return [], "no row for this model and target"
        rng = np.random.default_rng(0)
        keep, rule = chosen(d)
        shown = keep[:cfg.highlight_max]
        style = {e: (both[k % len(both)], SET_MARKERS[k // len(both) % len(SET_MARKERS)]) for k, e in enumerate(shown)}
        offset = dict(zip(shown, np.linspace(-.3, .3, len(shown)) if len(shown) > 1 else [0]))
        win = {tree: winners(d, tree) for tree in ("bstm", "fcm")}
        ax.set_xlim(-.6, len(runs) - .4)
        b = d.iloc[0]
        draw_band(ax, b["base_mean"], b["base_sd"])
        for i, (task, tree) in enumerate(runs):
            g, c = d[(d["task"] == task) & (d["tree"] == tree)], TREE_COLOUR[tree]
            ax.scatter(i + rng.uniform(-.14, .14, len(g)), g["mean"], s=10, color=c, alpha=.2, lw=0)
            for r in g[g["entity"].isin(style)].itertuples():  # same x offset in both tasks
                cc, m = style[r.entity]
                ax.errorbar(i + offset[r.entity], r.mean, yerr=r.std, fmt=m, ms=6, lw=1.2,
                            color=cc, mec=SURFACE, mew=.8, zorder=3)
            for o, w in win[tree].items():                     # filled where it won, hollow carried over
                r = g[g["entity"] == w["entity"]]
                if r.empty:
                    continue
                own = o == task
                ax.errorbar(i - .38 if own else i + .38, r["mean"].iloc[0], yerr=r["std"].iloc[0],
                            fmt=origin[o], ms=8, lw=1.5, color=c, zorder=4,
                            mfc=c if own else SURFACE, mec=SURFACE if own else c, mew=1.5)
        ax.set_xticks(range(len(runs)), [f"{tree}\n{task}" for task, tree in runs])
        for k in range(1, len(tasks)):
            ax.axvline(2 * k - .5, color=MUTED, lw=.6)
        handles = [Line2D([], [], ls="none", marker=origin[o], ms=7, color=TREE_COLOUR[tree],
                          label=f"{tree} best at {o}:  {w['label']} · {w['arm']}")
                   for tree in ("bstm", "fcm") for o, w in win[tree].items()]
        handles += [Line2D([], [], ls="none", marker=style[e][1], ms=6, color=style[e][0], label=e) for e in shown]
        if len(keep) > len(shown):
            handles.append(Line2D([], [], ls="none", label=f"… and {len(keep) - len(shown)} more (table below)"))
        handles.append(Patch(color=MUTED, alpha=.35, label=f"Age + Sex baseline:  {b['base_mean']:.3f} ± "
                                                           f"{b['base_sd']:.3f}  (n={int(b['base_n'])})"))
        return handles, (f"large = best at each task: filled where it won, hollow carried over\n"
                         f"coloured = {len(keep)} row(s) {rule} (best {len(shown)} shown)")

    n_lines = cfg.highlight_max + 2 * len(tasks) + 3
    fig, axes = plt.subplots(2 * len(models), len(cfg.targets), squeeze=False,
                             figsize=_size(cfg, 6.5 * len(cfg.targets), len(models) * (4 + .16 * n_lines * cfg.font_scale / cfg.fig_scale)),
                             gridspec_kw={"height_ratios": [4, .16 * n_lines * cfg.font_scale / cfg.fig_scale] * len(models)})
    for k, model in enumerate(models):
        for j, lab in enumerate(cfg.targets):
            ax, leg = axes[2 * k, j], axes[2 * k + 1, j]
            if (k, j) != (0, 0):
                ax.sharey(axes[0, 0])
            handles, title = plot_runs(ax, rows[(rows["phenotype"] == lab) & (rows["model"] == model)])
            ax.set_title(f"{model} · {lab}")
            leg.axis("off")
            if handles:
                leg.legend(handles=handles, loc="upper center", fontsize=7, title=title,
                           title_fontsize=7)
            else:
                leg.set_title(title, fontsize=7)
        axes[2 * k, 0].set_ylabel(cfg.score_name)
    fig.suptitle("B1  every row · dashed = that model's Age + Sex baseline, band ± sd · coloured = above it at "
                 f"{' and '.join(tasks)}, ± {cfg.spread_name}", fontsize=8, color=INK2, y=.995)
    layout(fig, cfg, )
    save(fig, "B1_rankings", cfg)
    plt.show()

def fig_factors(rows, cfg):
    """B2: one figure per axis of the grid (cfg.factors), rest and movie side by side per group,
    one row of panels per model over its own baseline (the model axis: one panel, a band each)."""
    tasks = list(cfg.tasks)
    colour, marker = dict(zip(tasks, TASK_COLOURS)), dict(zip(tasks, TASK_MARKERS))
    numeric = {"window": "window_s", "K_": "K"}                # ordered by size; the rest by median score
    pool = rows[rows["tree"].isin(cfg.factor_trees)]
    models = list(dict.fromkeys(sorted(pool["model"])))
    base = pool.groupby(["phenotype", "model"])[["base_mean", "base_sd"]].first()

    def levels(d, col):
        if col in numeric:
            return d.groupby(col)[numeric[col]].first().sort_values().index.tolist()
        return d.groupby(col)["mean"].median().sort_values(ascending=False).index.tolist()

    def compare(ax, d, col, lab, ms, lev):
        d = d.dropna(subset=[col])
        rng = np.random.default_rng(0)
        ax.set_xlim(-.6, len(lev) - .4)
        if col == "model":                                     # each model over its own band
            for i, v in enumerate(lev):
                b = _band(base, (lab, v))
                if b:
                    draw_band(ax, *b, (i - .45, i + .45))
        else:
            b = _band(base, (lab, ms[0]))
            if b:
                draw_band(ax, *b)
        if d.empty:
            _nothing(ax)
        for j, task in enumerate(tasks):
            dx, c = (j - (len(tasks) - 1) / 2) * .3, colour[task]
            for i, v in enumerate(lev):
                s = d.loc[(d[col] == v) & (d["task"] == task), "mean"]
                if s.empty:
                    continue
                ax.scatter(i + dx + rng.uniform(-.06, .06, len(s)), s, s=8, color=c, alpha=.25, lw=0)
                q1, q2, q3 = np.percentile(s, [25, 50, 75])
                ax.plot([i + dx] * 2, [q1, q3], color=c, lw=3, solid_capstyle="round", zorder=3)
                ax.plot(i + dx, q2, marker[task], ms=7, color=c, mec=SURFACE, mew=1, zorder=4)
        long = max(map(len, map(str, lev))) > 8
        ax.set_xticks(range(len(lev)), lev, rotation=30 if long else 0, ha="right" if long else "center")

    for k, (col, name) in enumerate(cfg.factors.items(), start=1):
        blocks = [None] if col == "model" else models          # None = every model in one panel
        fig, axes = plt.subplots(len(blocks), len(cfg.targets), squeeze=False, sharey=True,
                                 figsize=_size(cfg, 6.5 * len(cfg.targets), 3.6 * len(blocks) + .4))
        lev = levels(pool.dropna(subset=[col]), col)
        for r, model in enumerate(blocks):
            for ax, lab in zip(axes[r], cfg.targets):
                d = pool[(pool["phenotype"] == lab) & ((pool["model"] == model) if model else True)]
                compare(ax, d, col, lab, [model] if model else models, lev)
                ax.set_title(f"{model} · {lab}" if model else lab)
            axes[r, 0].set_ylabel(cfg.score_name)
        handles = [Line2D([], [], ls="none", marker=marker[t], ms=7, color=colour[t],
                          label=f"{t}: median, bar = middle half") for t in tasks]
        fig.legend(handles=handles + [Patch(color=MUTED, alpha=.35, label="that model's Age + Sex baseline ± sd")],
                   loc="upper right", ncol=3, fontsize=7, bbox_to_anchor=(1, 1.01))
        fig.suptitle(f"B2.{k}  {name}  ·  {', '.join(cfg.factor_trees)}", x=.01, ha="left", fontsize=10, color=INK, y=1.0)
        layout(fig, cfg, )
        save(fig, f"B2_{k}_{col}", cfg)
        plt.show()

def fig_performance(perf, cfg, title, legend, model, seeds=None, shares=None,
                    share_label=None, show=True, name="E1_performance", baseline=True,
                    pairs=None, pair_set="all", use_q=True, pair_label=None, mean_ms=8):
    """mean_ms: size of the mean's circle / diamond (and of its legend icon).
    E1: one model, one panel per phenotype; x = bstm | fcm, colour = task, a line per task
    from bstm to fcm; mean ± sd over the fold seeds (and each seed as a dot, from `seeds`), over
    that model's Age + Sex baseline. legend = the label of each tree (what was selected).
    Underneath (shares, Study.block_shares): what the bstm model uses, one row per variable type
    and task, bar = mean share of its |SHAP|, dots = each fold seed.
    pairs (transfer_tables.paired_transfer_test): a bracket with * (< .05) / ** (< .01) joins two
    points whose paired difference passes (q, or p with use_q=False); pair_set="all" (every pair
    tested) or "questions" (BS vs FC within a task, and rest vs movie within a model)."""
    tasks, trees = list(cfg.tasks), ["bstm", "fcm"]
    colour, marker = dict(zip(tasks, TASK_COLOURS)), dict(zip(tasks, TASK_MARKERS))
    order = ["covariates", "cells", "occupancy", "dynamics"]
    n = len(cfg.targets)
    fig = plt.figure(figsize=_size(cfg, 5 * n, 5 + (4.4 if shares is not None else 0)))
    gs = fig.add_gridspec(2 if shares is not None else 1, n, height_ratios=[5, 4.4] if shares is not None else [1])
    axes = [fig.add_subplot(gs[0, j]) for j in range(n)]
    rng = np.random.default_rng(0)
    for j, (ax, lab) in enumerate(zip(axes, cfg.targets)):
        if j:
            ax.sharey(axes[0])
            ax.tick_params(labelleft=False)
        p = perf[perf["phenotype"] == lab]
        ax.set_xlim(-.4, 1.4)
        if len(p) and baseline:                                # the Age + Sex baseline band
            draw_band(ax, p["base_mean"].iloc[0], p["base_sd"].iloc[0])
        else:
            ax.axhline(0, color=MUTED, lw=.6)
        ends = []                                              # (y, x, task): the line's name at its end
        for k, task in enumerate(tasks):
            h = p[p["task"] == task].set_index("tree").reindex(trees)
            x = np.arange(len(trees)) + (k - (len(tasks) - 1) / 2) * .1
            # No line between bstm and fcm. It joins two MODELS of the same
            # subjects, and a slope between them reads as a trend -- the
            # steeper the more convincing -- when the x axis is nominal and
            # the only content is "these two numbers". The points and their
            # intervals say it without the rhetoric.
            ax.errorbar(x, h["mean"], yerr=h["std"], fmt=marker[task], ls="none", ms=mean_ms, lw=1.6, color=colour[task],
                        mec=SURFACE, mew=1, zorder=3)
            if seeds is not None:                              # each fold seed, beside its mean
                for i, tree in enumerate(trees):
                    v = seeds[(seeds["phenotype"] == lab) & (seeds["task"] == task) & (seeds["tree"] == tree)]["score"]
                    ax.scatter(x[i] + (k - .5) * .12 + rng.uniform(-.02, .02, len(v)), v, s=10, color=colour[task],
                               alpha=.45, lw=0, zorder=2)
            last = h["mean"].last_valid_index()
            if last is not None:
                ends.append([h.loc[last, "mean"], x[trees.index(last)] + .12, task])
        if pairs is not None and len(pairs):                   # paired tests: a bracket per passing pair
            if pair_set not in ("all", "questions"):
                raise SystemExit('pair_set must be "all" or "questions"')
            col = "q" if use_q and "q" in pairs else "p"
            pr = pairs[(pairs["phenotype"] == lab) & (pairs[col] < .05)]
            if pair_set == "questions":
                pr = pr[(pr["task_a"] == pr["task_b"]) | (pr["tree_a"] == pr["tree_b"])]
            xpos = lambda tree, task: trees.index(tree) + (tasks.index(task) - (len(tasks) - 1) / 2) * .1
            top = float(np.nanmax(p["mean"] + p["std"])) if len(p) else 0.0
            span = float(np.nanmax(p["mean"] + p["std"]) - np.nanmin(p["mean"] - p["std"])) if len(p) else 1.0
            step = .09 * span
            pr = pr.assign(w=[abs(xpos(a, b) - xpos(c, d)) for a, b, c, d in
                              zip(pr["tree_a"], pr["task_a"], pr["tree_b"], pr["task_b"])]).sort_values("w")
            for i, r in enumerate(pr.itertuples()):            # narrow brackets low, wide ones above
                if r.task_a not in tasks or r.task_b not in tasks:
                    continue
                xa, xb = sorted([xpos(r.tree_a, r.task_a), xpos(r.tree_b, r.task_b)])
                y = top + step * (i + .6)
                ax.plot([xa, xa, xb, xb], [y - .3 * step, y, y, y - .3 * step], color=INK2, lw=.9,
                        zorder=4, clip_on=False)
                ax.text((xa + xb) / 2, y, "**" if getattr(r, col) < .01 else "*", ha="center",
                        va="bottom", fontsize=11, color=INK, zorder=4)
                ax.plot([xa], [y + step], alpha=0)             # room above, for autoscale
        ax.autoscale_view()
        gap = .05 * np.diff(ax.get_ylim())[0]                  # names never closer than this
        ends.sort()
        for e0, e1 in zip(ends, ends[1:]):
            e1[0] = max(e1[0], e0[0] + gap)
        for y, x, task in ends:
            ax.text(x, y, task, color=colour[task], va="center", fontsize=8)
        ax.set_xticks(range(len(trees)), trees)
        ax.set_title(lab)
    axes[0].set_ylabel(f"{cfg.score_name}\nmean ± {cfg.spread_name}"
                       + (", dots = fold seeds" if seeds is not None else ""))
    if shares is not None:
        rows = [(b, t) for b in order for t in tasks]
        for j, lab in enumerate(cfg.targets):
            ax = fig.add_subplot(gs[1, j])
            tr = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
            for r, (b, task) in enumerate(rows):
                v = shares[(shares["phenotype"] == lab) & (shares["task"] == task) & (shares["block"] == b)]["share"]
                ax.barh(r, v.mean(), height=.7, color=BLOCK_COLOUR[b], alpha=.5 if task == tasks[0] else .8, lw=0)
                ax.scatter(v, np.full(len(v), r), s=10, color=INK, zorder=3, lw=0)
                ax.text(max(v.max(), v.mean()) + .02, r, f"{100 * v.mean():.0f}%", va="center", fontsize=7, color=INK2)
                ax.plot(-.022, r, marker[task], ms=6, color=colour[task], transform=tr, clip_on=False)
            for r in range(len(tasks), len(rows), len(tasks)):
                ax.axhline(r - .5, color=MUTED, lw=.5)
            short = {"cells": "Transitions", "occupancy": "Occupancy", "dynamics": "Dynamics", "covariates": "Covariates"}
            centres = [len(tasks) * k + (len(tasks) - 1) / 2 for k in range(len(order))]   # one name per type
            ax.set_yticks(centres, [short[b] for b in order] if j == 0 else [""] * len(order), fontsize=7.5)
            ax.tick_params(axis="y", pad=16, length=0)         # room for the task's marker
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
            # the default describes the within-cohort case; a transfer has no
            # folds and explains the model on the TEST rows, which is a
            # different statement and has to read as one
            ax.set_xlabel(share_label or
                          "share of mean |SHAP| (out-of-fold), one dot per fold seed",
                          fontsize=8)
            ax.set_title(f"BS Model · what the {model} model uses ({lab})", fontsize=9)
    fig.legend(handles=[Line2D([], [], ls="none", marker=marker[t], ms=mean_ms * 7 / 8, color=colour[t], label=t) for t in tasks] +
                       ([Patch(color=BLOCK_COLOUR[b], label=b) for b in order] if shares is not None else []) +
                       ([Patch(color=MUTED, alpha=.35, label=f"{model} on Age + Sex only (the baseline) ± sd")]
                        if baseline else []) +
                       [Line2D([], [], ls="none", label=f"{tree} = {legend[tree]}") for tree in trees] +
                       ([Line2D([], [], ls="none", label=pair_label or (
                           "brackets: paired bootstrap over the same participants, "
                           + ("* q" if use_q else "* p") + " < .05, ** < .01"))]
                        if pairs is not None and len(pairs) else []),
               loc="lower center", ncol=4, fontsize=7.5)
    fig.suptitle(title, x=.01, ha="left", fontsize=10)
    layout(fig, cfg, rect=(0, .1, 1, .96))
    save(fig, name, cfg)
    if show:
        plt.show()
    return fig


def _pixels(fig, dpi=200):
    """A drawn figure as an RGBA array (for composing finished figures side by side)."""
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return plt.imread(buf)


def fig_figure4(left, right, cfg, titles=("Train in 80% Cam-CAN → test in 20% Cam-CAN",
                                         "Train in 100% Cam-CAN → test in 100% HCP"),
                name="figure4", dpi=200):
    """Manuscript Figure 4: two finished E1 figures (fig_performance(..., show=False)) side by side,
    each under its title, a dashed line between them. Left: cross-validated in Cam-CAN; right:
    trained on all of Cam-CAN and tested once on HCP. Composed as images, so each half keeps
    exactly its own layout."""
    a, b = _pixels(left, dpi), _pixels(right, dpi)
    h = max(a.shape[0], b.shape[0])
    w = a.shape[1] + b.shape[1]
    fig = plt.figure(figsize=(w / dpi, h / dpi * 1.08))
    gs = fig.add_gridspec(1, 2, width_ratios=[a.shape[1], b.shape[1]], wspace=.04,
                          left=0, right=1, bottom=0, top=.93)
    for k, (img, t) in enumerate(((a, titles[0]), (b, titles[1]))):
        ax = fig.add_subplot(gs[k])
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(t, fontsize=14, fontweight="bold", pad=12)
    fig.add_artist(Line2D([a.shape[1] / w] * 2, [.03, .97], ls="--",
                          color=MUTED, lw=1, transform=fig.transFigure))
    save(fig, name, cfg)
    plt.show()
    return fig


# ---------------------------------------------------------------------- SHAP -----
def fig_shares(contrib, cfg, title, xlabel="share of the model's mean |SHAP| (out-of-fold)", name="C_shares",
               score="ρ"):
    """C: one bar per model, grouped by model type, best CV first; segments = share of its mean |SHAP|."""
    order = ["covariates", "cells", "occupancy", "dynamics"]

    def plot(ax, c):
        share = c.pivot_table(index="label", columns="block", values="share", aggfunc="sum").reindex(columns=order).fillna(0)
        first = c.groupby("label")[["model", "cv"]].first().sort_values(["model", "cv"], ascending=[True, False])
        share = share.loc[first.index[::-1]]                   # barh draws bottom-up
        left = np.zeros(len(share))
        for b in order:
            ax.barh(range(len(share)), share[b], left=left, height=.75, color=BLOCK_COLOUR[b], edgecolor=SURFACE, lw=1)
            left += share[b].to_numpy()
        cv = c.groupby("label")["cv"].first()
        ax.set_yticks(range(len(share)), [f"{l}   {score}={cv[l]:.2f}" for l in share.index], fontsize=6.5)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        bottom_up = first["model"].to_numpy()[::-1]
        for k in np.nonzero(bottom_up[1:] != bottom_up[:-1])[0]:          # between two models
            ax.axhline(k + .5, color=INK, lw=.8)
        for m in dict.fromkeys(bottom_up):                                 # the model's name, once
            ax.text(1.01, np.nonzero(bottom_up == m)[0].mean(), m, transform=ax.get_yaxis_transform(),
                    rotation=-90, va="center", fontsize=8, color=INK2)

    n = contrib.groupby(["task", "phenotype"])["label"].nunique().max()
    h = len(cfg.tasks) * (.9 + .19 * n)
    fig, axes = plt.subplots(len(cfg.tasks), len(cfg.targets), squeeze=False, figsize=_size(cfg, 7.5 * len(cfg.targets), h))
    for (i, task), (j, lab) in ((a, b) for a in enumerate(cfg.tasks) for b in enumerate(cfg.targets)):
        plot(axes[i, j], contrib[(contrib["task"] == task) & (contrib["phenotype"] == lab)])
        axes[i, j].set_title(f"{task} · {lab}", fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    fig.legend(handles=[Patch(color=BLOCK_COLOUR[b], label=b) for b in order], loc="upper right",
               ncol=4, fontsize=8, bbox_to_anchor=(1, 1.0))
    fig.suptitle(title, x=.01, ha="left", fontsize=10)
    layout(fig, cfg, rect=(0, 0, 1, 1 - .3 / h))
    save(fig, name, cfg)
    plt.show()

def fig_predicted(deep, cfg, title):
    """E2.1: observed HADS category vs out-of-fold prediction; bar = middle half, marker = median."""
    fig, axes = plt.subplots(len(cfg.tasks), len(cfg.targets), squeeze=False, sharey=True,
                             figsize=_size(cfg, 5.5 * len(cfg.targets), 3.4 * len(cfg.tasks)))
    rng = np.random.default_rng(0)
    for (i, task), (j, lab) in ((a, b) for a in enumerate(cfg.tasks) for b in enumerate(cfg.targets)):
        ax, d = axes[i, j], deep[task, lab]
        levels = [k for k in range(len(cfg.ordinal_levels)) if (d["y"] == k).any()]
        for x, k in enumerate(levels):
            p = d["pred"][d["y"] == k]
            ax.scatter(x + rng.uniform(-.18, .18, len(p)), p, s=7, color=INK2, alpha=.3, lw=0)
            q1, q2, q3 = np.percentile(p, [25, 50, 75])
            ax.plot([x, x], [q1, q3], color=INK, lw=3, solid_capstyle="round")
            ax.plot(x, q2, "o", ms=7, color=INK, mec=SURFACE, mew=1)
        ax.set_xticks(range(len(levels)), [f"{cfg.ordinal_levels[k]}\n(n={int((d['y'] == k).sum())})" for k in levels])
        same = "" if np.isnan(d["rho_selection"]) else ("  ✓ = select-bstm" if abs(d["rho"] - d["rho_selection"]) < 1e-6
                                                         else f"  (select-bstm: {d['rho_selection']:.2f})")
        ax.set_title(f"{task} · {lab}   (out-of-fold ρ = {d['rho']:.2f}{same})", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("predicted HADS level")
    fig.suptitle(title, x=.01, ha="left", fontsize=10)
    layout(fig, cfg, rect=(0, 0, 1, .96))
    save(fig, "E2_1_predicted", cfg)
    plt.show()

def fig_stability(deep, cfg, title, xlabel="mean |SHAP| (out-of-fold), one dot per fold seed"):
    """E2.2: each panel's top_vars variables (average over seeds): one dot per seed, bar = average.
    Right: the direction (↑ higher values push the prediction up, ↓ down, ↕ the seeds disagree)
    and how many seeds rank it in their own top_vars."""
    fig, axes = plt.subplots(len(cfg.tasks), len(cfg.targets), squeeze=False,
                             figsize=_size(cfg, 6.8 * len(cfg.targets), (1 + .32 * cfg.top_vars) * len(cfg.tasks)))
    for (i, task), (j, lab) in ((a, b) for a in enumerate(cfg.tasks) for b in enumerate(cfg.targets)):
        ax, d = axes[i, j], deep[task, lab]
        M, sign = d["by_seed"], np.sign(d["sign_by_seed"])
        top = np.argsort(M.mean(0))[::-1][:cfg.top_vars][::-1]
        in_top = (np.argsort(np.argsort(-M, axis=1), axis=1) < cfg.top_vars).sum(0)
        for row, v in enumerate(top):
            ax.barh(row, M[:, v].mean(), height=.6, color=BLOCK_COLOUR[d["blocks"][v]], alpha=.45, lw=0)
            ax.scatter(M[:, v], np.full(len(M), row), s=12, color=INK, zorder=3, lw=0)
            arrow = "↑" if (sign[:, v] > 0).all() else "↓" if (sign[:, v] < 0).all() else "↕"
            ax.text(1.01, row, f"{arrow} {in_top[v]}/{len(M)}", transform=ax.get_yaxis_transform(), va="center",
                    fontsize=7, color=INK if in_top[v] == len(M) else MUTED)
        from fmri_decomposition.figures import state_names as sn
        ax.set_yticks(range(len(top)), [sn.var_label(d["names"][v]) for v in top], fontsize=7.5)
        ax.set_title(f"{task} · {lab}", fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    fig.legend(handles=[Patch(color=BLOCK_COLOUR[b], alpha=.45, label=b) for b in BLOCK_COLOUR] +
                       [Line2D([], [], ls="none", label=f"↑/↓ = direction in every seed (↕ = they disagree); "
                                                        f"k/{len(cfg.seeds_stab)} = seeds ranking it top {cfg.top_vars}")],
               loc="upper right", ncol=5, fontsize=7.5, bbox_to_anchor=(1, 1.0))
    fig.suptitle(title, x=.01, ha="left", fontsize=10)
    layout(fig, cfg, rect=(0, 0, 1, .96))
    save(fig, "E2_2_stability", cfg)
    plt.show()


# ------------------------------------------------------------------ the state graph ---
def pct(v):
    """A share as %, never rounded to a misleading 0: a rarely visited state still has transitions."""
    return "0%" if v == 0 else "<0.1%" if v < .001 else f"{100 * v:.1f}%" if v < .01 else f"{100 * v:.0f}%"

def away(direction):
    """ha / va that make a label grow AWAY from its anchor along `direction` (never back over it)."""
    x, y = direction / np.linalg.norm(direction)
    return ("left" if x > .35 else "right" if x < -.35 else "center",
            "bottom" if y > .35 else "top" if y < -.35 else "center")

def box(xy, text, fs=1.0):
    """A label's box in data units, (x, y, half width, half height), for ~6.5 pt text (x fs) on a ~4.6 in panel."""
    lines = str(text).split("\n")                      # several lines: the longest sets the width
    return (xy[0], xy[1], (.5 * max(map(len, lines)) * .042 + .02) * fs, .05 * len(lines) * fs)

def clear_of(b, centres, radii, boxes):
    """True if label box b touches no state's circle and no label already placed."""
    x, y, hw, hh = b
    dx = np.maximum(np.abs(centres[:, 0] - x) - hw, 0)
    dy = np.maximum(np.abs(centres[:, 1] - y) - hh, 0)
    return (bool((dx ** 2 + dy ** 2 > (radii + .015) ** 2).all())
            and all(abs(x - bx) > hw + bw or abs(y - by) > hh + bh for bx, by, bw, bh in boxes))

def diagram(ax, T, occ, edges, wmax, omax, compare=False, hit_T=None, hit_occ=None, note_T=None, note_occ=None,
            colour=RED, fs=1.0, room=1.0, occ_labels=True, loops=True, uniform=False, base_colour=None):
    """A state diagram on a circle. Circle area = time in state, loop = p(stay), arrow width =
    p(j | i). With `compare`, everything not highlighted is grey. hit_T / hit_occ are drawn in
    `colour`, with note_T / note_occ (pp) written beside them; an empty note is not written.
    fs = font scale, room = panel size scale (label boxes are measured in data units: fs / room).
    occ_labels=False: the state's name only, no time in state (shown elsewhere); loops=False: no
    loop, or one bool per state (the loops kept); uniform=True: every arrow thin and dashed, the same
    width (arrows too rare for width); base_colour: the colour of what is not highlighted (default:
    grey with compare, else dark)."""
    K = len(occ)
    hit_T = np.zeros((K, K), bool) if hit_T is None else hit_T
    hit_occ = np.zeros(K, bool) if hit_occ is None else hit_occ
    ang = np.pi / 2 - 2 * np.pi * np.arange(K) / K
    pos = np.column_stack([np.cos(ang), np.sin(ang)])
    radius = lambda o: .05 + .17 * np.sqrt(o / omax)          # area ~ time in state
    base = base_colour or (GREY if compare else INK2)      # the colour of what is not highlighted
    radii = np.array([radius(o) for o in occ])
    nodes = [ax.add_patch(Circle(pos[k], radius(occ[k]), zorder=4, lw=1.2 if hit_occ[k] else .7,
                                 fc=matplotlib.colors.to_rgba(colour, .3) if hit_occ[k] else NODE,
                                 ec=colour if hit_occ[k] else INK2)) for k in range(K)]
    placed = []                                               # label boxes, so none lands on another
    for k in range(K):                                        # loops and the states' labels first:
        u, r = pos[k] / np.linalg.norm(pos[k]), radius(occ[k])   # their places are fixed
        th = np.degrees(np.arctan2(u[1], u[0]))
        if (loops if np.ndim(loops) == 0 else loops[k]):     # loops: True / False / one bool per state
            ax.add_patch(Arc(pos[k] + u * (r + .045), .11, .11, theta1=th - 140, theta2=th + 140, zorder=2,
                             lw=.3 + 4.5 * T[k, k] / wmax,   # the arrows' rule
                             color=colour if hit_T[k, k] else base))
        occ_note = note_occ[k] if hit_occ[k] and note_occ is not None and note_occ[k] else None
        from fmri_decomposition.figures import state_names as sn
        ax.text(*pos[k], str(k), ha="center", va="center", fontsize=7.5 * fs, gid="scaled", color=INK, zorder=6)
        at, lab = pos[k] * (1 + (r + .36) / np.linalg.norm(pos[k])), pct(occ[k]) + (f" ({occ_note})" if occ_note else "")
        if not occ_labels:
            lab = ""
        if sn.active():                                       # the state's name above its time in state
            import textwrap                                   # a long name on two lines, not one long one
            name = textwrap.fill(sn._NAMES.get(k, f'S{k}'), 16)
            lab = f"{name}\n{lab}" if lab else name
        ax.text(*at, lab, ha="center", va="center", fontsize=6.5 * fs, gid="scaled", color=colour if occ_note else INK2, zorder=6)
        placed.append(box(at, lab, fs / room))                           # time in state, beside it
        if hit_T[k, k] and note_T is not None and note_T[k, k]:   # a loop's change: from its outer
            side = np.array([u[1], -u[0]])                    # corner, sideways, a little over it
            d = (u + side) / np.linalg.norm(u + side)
            ha, va = away(d)
            corner = pos[k] + u * (r + .045) + d * .055
            ax.annotate(note_T[k, k], corner, xytext=-1.5 * d, textcoords="offset points", ha=ha, va=va,
                        fontsize=6.2 * fs, gid="scaled", color=colour, zorder=7,
                        bbox=dict(boxstyle="round,pad=.12", fc=SURFACE, ec="none", alpha=.8))
            _, _, hw, hh = box(corner, note_T[k, k], fs / room)
            placed.append(box(corner + np.array([{"left": hw, "right": -hw}.get(ha, 0),
                                                 {"bottom": hh, "top": -hh}.get(va, 0)]), note_T[k, k], fs / room))
    for i, j in edges:                                        # transitions
        hit = hit_T[i, j]
        ax.add_patch(FancyArrowPatch(pos[i], pos[j], connectionstyle="arc3,rad=.18", arrowstyle="-|>",
                                     patchA=nodes[i], patchB=nodes[j], shrinkA=2, shrinkB=3,
                                     mutation_scale=7 if uniform else 6 + 6 * T[i, j] / wmax,   # colour never changes the width
                                     lw=.8 if uniform else .3 + 4.5 * T[i, j] / wmax,
                                     linestyle="--" if uniform else "-",
                                     color=colour if hit else base, alpha=1 if hit else .7, zorder=3 if hit else 2))
        if hit and note_T is not None and note_T[i, j]:       # beside the middle of the curve
            # centred just outside the curve's middle (the curve itself bulges .09 out): beside the
            # line on a long arrow, over it only where a short one leaves no room. If that spot is
            # on a circle or another label, slide away from the curve, outward first, to the nearest
            # free one.
            (x1, y1), (x2, y2) = pos[i], pos[j]
            perp = np.array([y2 - y1, x1 - x2])
            curve, n = (pos[i] + pos[j]) / 2 + .09 * perp, perp / np.linalg.norm(perp)
            candidates = [(pos[i] + pos[j]) / 2 + .17 * perp] + [
                curve + side * t * n for t in (.08, .12, .16, .2, .25, .3, .36, .42, .5) for side in (1, -1)]
            mid = next((c for c in candidates if clear_of(box(c, note_T[i, j], fs / room), pos, radii, placed)), candidates[0])
            ax.text(*mid, note_T[i, j], ha="center", va="center", fontsize=6.5 * fs, gid="scaled", color=colour, zorder=5,
                    bbox=dict(boxstyle="round,pad=.15", fc=SURFACE, ec="none", alpha=.85))
            placed.append(box(mid, note_T[i, j], fs / room))
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.75, 1.75)                                  # room for the top / bottom labels
    ax.set_aspect("equal")
    ax.axis("off")

# the dynamics beside the diagrams: symbol, name, format. "⏱" is drawn (few fonts have it).
DYN_SHOW = {"switch_rate": ("⇄", "switch rate", "{:.2f}"), "mean_dwell_s": ("⏱", "mean dwell", "{:.0f} s"),
            "entropy_rate_bits": ("H", "entropy rate", "{:.2f} bits"), "dispersion": ("✳", "dispersion", "{:.2f}"),
            "n_distinct_transitions": ("#", "distinct transitions", "{:.0f}"),
            "self_transition_rate": ("↺", "self-transition rate", "{:.2f}"),
            "switches_per_min": ("⇄/min", "switches per min", "{:.1f}"),
            "n_states_visited": ("K", "states visited", "{:.1f}")}

# a stopwatch as a marker path: dial, crown, one hand (few fonts have "⏱")
STOPWATCH = matplotlib.path.Path.make_compound_path(
    matplotlib.path.Path.unit_circle(), matplotlib.path.Path([[0, 1], [0, 1.35]]),
    matplotlib.path.Path([[-.3, 1.4], [.3, 1.4]]), matplotlib.path.Path([[0, 0], [.45, .45]]))

def _marker(sym):
    return STOPWATCH if sym == "⏱" else f"${sym}$" if sym != "#" else r"$\#$"

def stopwatch(ax, x, y, r, colour):
    """A stopwatch at (x, y), radius r in data units: dial, crown, one hand."""
    ax.add_patch(Circle((x, y), r, fc="none", ec=colour, lw=1.4, zorder=6))
    ax.plot([x, x], [y + r, y + 1.35 * r], color=colour, lw=1.6, solid_capstyle="butt", zorder=6)
    ax.plot([x - .3 * r, x + .3 * r], [y + 1.4 * r] * 2, color=colour, lw=1.6, solid_capstyle="round", zorder=6)
    ax.plot([x, x + .45 * r], [y, y + .45 * r], color=colour, lw=1.4, solid_capstyle="round", zorder=6)

EDGE = 1.55                                                       # the diagram's side, with its % labels

def dynamics_column(ax, dyn, side, colour, fs=1.0, icon=1.0, gap=1.0, pt=.01, away=None):
    """The panel's dynamics as a column of symbol + value beside the diagram on `side` (-1 left,
    +1 right). The items are .16 x gap apart; the column is .16 x away from the diagram (away=None:
    the same as between the items). A passing one is coloured, with its change underneath.
    fs = font scale; pt = one typographic point in data units (the panel's real scale).
    icon = symbol size x the font, or "fit": as large as lets the column span the diagram, from
    the top state's circle to the bottom one's (without the % labels)."""
    top, bottom = 1.22, -1.22                                     # the circles' extent
    d = .16 * gap
    line = 6.3 * fs * 1.25 * pt                                   # one line of the value text
    small = .3 * line
    n = len(dyn)
    if icon == "fit":
        icon_h = (top - bottom - (n - 1) * d) / n - 2 * line - small
        floor = .75 * 10.5 * fs * .5 * pt                         # never below half the default symbol
        if icon_h < floor:
            print(f"dyn_icon='fit': {n} items, their values and {n - 1} gaps of {d:.2f} do not fit the "
                  f"diagram's height; symbols at half size instead (lower dyn_gap or show fewer dynamics)")
            icon_h = floor
    else:
        icon_h = .75 * 10.5 * fs * icon * pt                      # a glyph is ~3/4 of its font size
    block = icon_h + small + 2 * line                             # the change line is always reserved
    labels = [DYN_SHOW[r.variable][2].format(r.value) for r in dyn.itertuples()]
    half = max(max(map(len, labels)) * .55 * 6.3 * fs * pt, icon_h) / 2   # the column's half width
    x = (EDGE + .16 * (gap if away is None else away) + half) * side
    y = (n * block + (n - 1) * d) / 2                             # centred on the diagram
    for r, lab in zip(dyn.itertuples(), labels):
        sym = DYN_SHOW[r.variable][0]
        c = colour if r.hit else INK2
        if sym == "⏱":
            rr = icon_h / 2.4                                     # dial + crown = 2.4 radii
            stopwatch(ax, x, y - 1.4 * rr, rr, c)
        else:
            ax.text(x, y - icon_h / 2, sym, ha="center", va="center", fontsize=icon_h / pt / .75, color=c, gid="scaled")
        yv = y - icon_h - small - line / 2
        ax.text(x, yv, lab, ha="center", va="center", fontsize=6.3 * fs, color=c, gid="scaled")
        if r.hit:
            ax.text(x, yv - line, f"{100 * r.change:+.0f}%", ha="center", va="center", fontsize=6.3 * fs,
                    color=c, gid="scaled")
        y -= block + d

def share_edges(T, occ, share=.5):
    """The smallest set of transitions i != j that carries `share` of the moves between states:
    flows occ_i * p(j | i), largest first, until their sum reaches `share` of all of them."""
    K = len(occ)
    off = [(a, b) for a in range(K) for b in range(K) if a != b]
    flow = np.array([occ[a] * T[a, b] for a, b in off])
    if flow.sum() <= 0:
        return set()
    order = np.argsort(-flow)
    n = int(np.searchsorted(np.cumsum(flow[order]) / flow.sum(), share) + 1)
    return {off[i] for i in order[:n]}


def fig_graph(pooled, marks, cfg, refs, colours, title, meaning, name, dyn=None, fs=None, icon=None, gap=None, away=None,
              grey_compared=True, edge_rule="top", edge_share=.5, p_min=None, arrange="groups", control="Control",
              base_edges=None):
    """Rows = Normal, then each phenotype; columns = tasks. pooled[(task, group)] = (p(j | i), occ, n).
    refs[(task, group)] = the panel it is compared with (its items in marks are highlighted in
    colours[(task, group)]); a panel without a ref is drawn as it is. grey_compared: the compared
    panels' other arrows in light grey (False: the same dark grey as Normal's). dyn (Study.dynamics_marks) adds
    each panel's dynamics as a column of symbols: left of the first task, right of the others. Every panel draws the Normal
    group's edge_top strongest arrows of every task, plus its own highlighted ones, on ONE width scale.
    edge_rule, the arrows besides the highlighted ones (always drawn):
      "top"   the cfg.edge_top strongest p(j | i) of Normal in each task (the former rule; loops all);
      "share" the smallest set of Normal's transitions i != j carrying `edge_share` of its moves
              between states (flow occ_i * p(j | i)), in each task -- the count as a share; loops all;
      "p_min" each panel its own: arrows AND loops with p(j | i) >= p_min, a number or
              {(task, group): number} (a panel not in the dict: no cut);
      "fixed" the same arrows and loops in every panel: base_edges = (set of (i, j), loops per state),
              e.g. Figure 2b's frequent transitions (cohorts.read_figure2_edges).
    arrange: "groups" (rows = Normal, then each phenotype; columns = tasks) | "symptom_task" (no
    Normal panels: rows = tasks, columns = phenotypes, a 2 x 2 for 2 x 2; titles "a. Difference in
    Anxiety vs <control> at Rest", letters across the rows)."""
    fs = cfg.font_scale if fs is None else fs                  # the diagrams' own text, scaled here
    icon = cfg.dyn_icon if icon is None else icon
    gap = cfg.dyn_gap if gap is None else gap
    away = cfg.dyn_away if away is None else away
    room = cfg.fig_scale
    columns = []                                              # drawn after the layout
    tasks, groups = list(cfg.tasks), ["Normal", *cfg.targets]
    K = len(pooled[tasks[0], "Normal"][1])
    off = [(a, b) for a in range(K) for b in range(K) if a != b]
    if edge_rule == "top":
        base = set().union(*(sorted(off, key=lambda e: -pooled[t, "Normal"][0][e])[:cfg.edge_top] for t in tasks))
    elif edge_rule == "share":
        base = set().union(*(share_edges(*pooled[t, "Normal"][:2], edge_share) for t in tasks))
    elif edge_rule == "fixed":
        if base_edges is None:
            raise SystemExit('edge_rule "fixed" needs base_edges = (edges, loops)')
        base = {tuple(map(int, e)) for e in base_edges[0]}
    elif edge_rule != "p_min":
        raise SystemExit('edge_rule must be "top", "share", "p_min" or "fixed"')
    cut = (lambda t, g: (p_min.get((t, g)) if isinstance(p_min, dict) else p_min))
    panels = {}
    for t in tasks:
        for g in groups:
            hT, hO = np.zeros((K, K), bool), np.zeros(K, bool)
            nT, nO = np.full((K, K), "", dtype=object), [""] * K
            if (t, g) in refs:
                for r in marks[(marks["task"] == t) & (marks["group"] == g) & marks["hit"]].itertuples():
                    if r.block == "cells":
                        a, b = map(int, r.variable.split("->"))
                        hT[a, b], nT[a, b] = True, r.note
                    else:
                        k = int(r.variable.split("_")[1])
                        hO[k], nO[k] = True, r.note
            if edge_rule == "p_min":
                c = cut(t, g)
                T_ = pooled[t, g][0]
                own = {e for e in off if c is None or T_[e] >= c}
                loop_keep = np.ones(K, bool) if c is None else (np.diag(T_) >= c) | np.diag(hT)
            elif edge_rule == "fixed":
                own, loop_keep = base, np.asarray(base_edges[1], bool) | np.diag(hT)
            else:
                own, loop_keep = base, np.ones(K, bool)
            panels[t, g] = (hT, hO, nT, nO, sorted(own | {e for e in off if hT[e]}), loop_keep)
    wmax = max((pooled[k][0][e] for k, p in panels.items() for e in p[4]),
               default=max(float(np.diag(pooled[k][0]).max()) for k in panels))
    omax = max(pooled[k][1].max() for k in panels)
    out = EDGE + .16 * away + .6                              # the panel's outer edge with the dynamics
    w = 4.6 + (out - 1.6) * 1.15 if dyn is not None else 4.6
    if arrange == "symptom_task":
        cells = [(i, j, g, t) for i, t in enumerate(tasks) for j, g in enumerate(cfg.targets)]
        nr, nc = len(tasks), len(cfg.targets)
    elif arrange == "groups":
        cells = [(i, j, g, t) for i, g in enumerate(groups) for j, t in enumerate(tasks)]
        nr, nc = len(groups), len(tasks)
    else:
        raise SystemExit('arrange must be "groups" or "symptom_task"')
    fig, axes = plt.subplots(nr, nc, squeeze=False, figsize=_size(cfg, w * nc, 5.3 * nr + .6))
    for n_, (i, j, g, t) in enumerate(cells):
        T, occ, n = pooled[t, g]
        hT, hO, nT, nO, edges, loop_keep = panels[t, g]
        who = "Normal on both scales" if g == "Normal" else f"{g}, {cfg.case_from}+"
        ref = refs.get((t, g))
        if dyn is not None:
            columns.append((axes[i, j], dyn[(dyn["task"] == t) & (dyn["group"] == g)], -1 if j == 0 else 1,
                            colours.get((t, g), INK2) if ref is not None else INK2))
        if ref is None:
            diagram(axes[i, j], T, occ, edges, wmax, omax, fs=fs, room=room, loops=loop_keep)
            axes[i, j].set_title(f"{t} · {who} (n={n})", fontsize=9.5)
            if dyn is not None:
                axes[i, j].set_xlim(*((-out, 1.6) if j == 0 else (-1.6, out)))
            continue
        # against another group, the rest goes grey; against the same group in the other task, it
        # stays dark: the Normal diagram is still itself, only its changes are marked
        diagram(axes[i, j], T, occ, edges, wmax, omax, compare=grey_compared and ref[1] != g, hit_T=hT, hit_occ=hO, note_T=nT,
                note_occ=nO, colour=colours[t, g], fs=fs, room=room, loops=loop_keep)
        vs = ref[0] if ref[1] == g else ref[1]
        if arrange == "symptom_task":
            axes[i, j].set_title(f"{chr(97 + n_)}. Difference in {g.title()} vs {control} at {t.title()}",
                                 fontsize=11, fontweight="bold", loc="left", gid="verbatim")
        else:
            axes[i, j].set_title(f"{t} · {who} (n={n}) vs {vs}", fontsize=9.5)
        if dyn is not None:
            axes[i, j].set_xlim(*((-out, 1.6) if j == 0 else (-1.6, out)))
    fig.legend(handles=[
        Line2D([], [], ls="none", marker="o", ms=10, mfc=NODE, mec=INK2, label="circle area = time in state (%)"),
        Line2D([], [], color=INK2, lw=2.5, label="arrow width = p(j | i): share of moves out of i that go to j"),
        Line2D([], [], ls="none", marker=r"$\circlearrowleft$", ms=12, color=INK2, label="loop = p(stay): thicker = held longer"),
        *[Line2D([], [], color=c, lw=2.5, label=m) for c, m in meaning],
        *([Line2D([], [], ls="none", marker=_marker(DYN_SHOW[v][0]), ms=11, mfc="none", mec=INK2, color=INK2,
                  label=DYN_SHOW[v][1]) for v in dict.fromkeys(dyn["variable"])] if dyn is not None else [])],
        loc="lower center", ncol=3 if dyn is not None else 2, fontsize=7.5, bbox_to_anchor=(.5, 0))
    fig.suptitle(title, x=.01, ha="left", fontsize=10)
    rows = int(np.ceil((3 + len(meaning) + (dyn["variable"].nunique() if dyn is not None else 0)) / (3 if dyn is not None else 2)))
    layout(fig, cfg, rect=(0, rows * 7.5 * cfg.font_scale * 1.7 / 72 / fig.get_figheight(), 1, .97))
    for ax, d, side, c in columns:                             # now each panel's scale is known
        ax.apply_aspect()
        box = ax.get_position()
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        pt = max((x1 - x0) / (box.width * fig.get_figwidth() * 72), (y1 - y0) / (box.height * fig.get_figheight() * 72))
        dynamics_column(ax, d, side, c, fs, icon, gap, pt, away)
    save(fig, name, cfg)
    plt.show()


def fig_k_curve(rows, cfg, trees=("bstm",)):
    """B2.K: three views of the same axis -- score, hit rate, and why they move.

    K is not just another axis of the grid. It is the only one that changes how
    many predictors the model must estimate: K states give K*K transition
    cells, so K=27 is 729 of them and K=8 is 64, from the same subjects. Two
    opposite things therefore happen as K grows:

      a finer description of the brain may carry MORE signal
      more predictors from the same n are estimated WORSE

    Simulation with this pipeline's own estimator (RidgeCV, 5 folds) puts
    numbers on the second. At a true R^2 of 0.20 and n=168, power is 11% with
    729 predictors and 81% with 64; at n=649, 84% and 100%. The null's 95th
    percentile alone falls from +0.145 to +0.066.

    THE MEDIAN IS NOT THE VERDICT, and an earlier version of this figure
    invited reading it as one. The question "can a model at this K work?" is
    about the BEST model at that K, not the typical one, and a median sitting
    on the baseline is perfectly compatible with individual models well above
    it -- which is what B1 shows. So three rows:

      score      the median (line) AND the best model at that K (hollow
                 marker). Read the hollow marker with the count below it: a
                 maximum over sixty models beats a maximum over three for no
                 reason but the sixty.
      hit rate   the SHARE of models at that K that beat their own baseline.
                 This is the count-normalised version of the same question,
                 and the one to trust when the counts differ as much as they
                 do here. Flat across K means small K loses nothing.
      cost       predictors per subject, from the selection's own n_features
                 and n rather than K*K, since the `all` arm adds occupancy and
                 dynamics on top of the cells.

    Three panels rather than three scales on one: a score, a proportion and a
    ratio share no units, and crossings between them would read as findings.
    """
    tasks = list(cfg.tasks)
    colour, marker = dict(zip(tasks, TASK_COLOURS)), dict(zip(tasks, TASK_MARKERS))
    pool = rows[rows["tree"].isin(trees)].dropna(subset=["K"])
    if pool.empty:
        raise SystemExit(f"no rows with a K for tree(s) {trees} -- fcm has no states")
    pool = pool.assign(K=pool["K"].astype(int),
                       over=lambda d: d["mean"] > d["base_mean"])
    ks = sorted(pool["K"].unique())
    base = pool.groupby(["phenotype", "model"])[["base_mean", "base_sd"]].first()
    models = list(dict.fromkeys(sorted(pool["model"])))

    fig, axes = plt.subplots(3, len(cfg.targets), squeeze=False, sharex=True,
                             figsize=_size(cfg, 5.4 * len(cfg.targets), 8.0),
                             gridspec_kw={"height_ratios": [2.1, 1.1, 1]})
    for c, lab in enumerate(cfg.targets):
        top, mid, bot = axes[0][c], axes[1][c], axes[2][c]
        d = pool[pool["phenotype"] == lab]
        top.set_xlim(min(ks) - .5, max(ks) + .5)
        b = _band(base, (lab, models[0]))
        if b:
            draw_band(top, *b)
        if d.empty:
            _nothing(top)
        for task in tasks:
            s = d[d["task"] == task]
            if s.empty:
                continue
            g = s.groupby("K")["mean"]
            med = g.median().reindex(ks)
            q1, q3 = g.quantile(.25).reindex(ks), g.quantile(.75).reindex(ks)
            best = g.max().reindex(ks)
            cnt = g.size().reindex(ks).fillna(0)
            top.fill_between(ks, q1, q3, color=colour[task], alpha=.16, lw=0)
            # Solid only between ADJACENT K. A single line through the range
            # drew the stretch from K=14 to K=21 -- where no model exists --
            # as if it had been measured.
            for u, v in zip(ks, ks[1:]):
                if np.isnan(med[u]) or np.isnan(med[v]):
                    continue
                adj = v - u <= 1
                top.plot([u, v], [med[u], med[v]], color=colour[task], lw=2,
                         ls="-" if adj else (0, (3, 2)), solid_capstyle="round",
                         zorder=2)
            # Marker area in proportion to how many models the median is of:
            # without it a median of three sits beside a median of sixty and
            # reads the same.
            top.scatter(ks, med, s=14 + 46 * cnt / max(cnt.max(), 1),
                        marker=marker[task], color=colour[task],
                        edgecolor=SURFACE, linewidth=1.2, zorder=4)
            top.scatter(ks, best, s=30, marker=marker[task], facecolor="none",
                        edgecolor=colour[task], linewidth=1.2, zorder=3)

            # hit rate: a proportion, so the unequal counts do not distort it
            rate = s.groupby("K")["over"].mean().reindex(ks)
            for u, v in zip(ks, ks[1:]):
                if np.isnan(rate[u]) or np.isnan(rate[v]):
                    continue
                mid.plot([u, v], [rate[u], rate[v]], color=colour[task], lw=2,
                         ls="-" if v - u <= 1 else (0, (3, 2)),
                         solid_capstyle="round")
            mid.scatter(ks, rate, s=14 + 46 * cnt / max(cnt.max(), 1),
                        marker=marker[task], color=colour[task],
                        edgecolor=SURFACE, linewidth=1.2, zorder=4)

        top.set_title(lab, loc="left")
        mid.set_ylim(-.04, 1.04)
        mid.axhline(.5, color=MUTED, ls=":", lw=.8)
        if c == 0:
            top.set_ylabel(cfg.score_name)
            mid.set_ylabel("share above\nits baseline")

        if {"n_features", "n"} <= set(d.columns):
            r = (d.assign(ratio=d["n_features"] / d["n"])
                  .groupby("K")["ratio"].median().reindex(ks))
            bot.plot(ks, r, color=INK2, lw=2, solid_capstyle="round")
            bot.plot(ks, r, "o", ms=5, color=INK2, mec=SURFACE, mew=1.2)
            bot.axhline(1, color=RED, ls="--", lw=.9)
            bot.text(min(ks), 1, "as many predictors as subjects ", color=RED,
                     fontsize=7, va="bottom", ha="left")
            bot.set_yscale("log")
            if c == 0:
                bot.set_ylabel("predictors\nper subject")
        else:
            bot.set_axis_off()
            bot.text(.5, .5, "n_features / n not in the summary", ha="center",
                     va="center", color=MUTED, transform=bot.transAxes)
        per_k = d.groupby("K").size().reindex(ks).fillna(0).astype(int)
        for k_, c_ in zip(ks, per_k):
            bot.annotate(str(c_), (k_, 0), xycoords=("data", "axes fraction"),
                         xytext=(0, -26), textcoords="offset points",
                         ha="center", fontsize=6, color=MUTED, gid="scaled")
        bot.set_xlabel("number of states (K)", labelpad=14)
        bot.set_xticks([k_ for n_, k_ in enumerate(ks)
                        if n_ == 0 or n_ == len(ks) - 1 or k_ % 5 == 0])

    handles = [Line2D([], [], marker=marker[t], ms=7, color=colour[t],
                      label=f"{t}: median (filled), best (hollow)") for t in tasks]
    fig.legend(handles=handles + [Patch(color=MUTED, alpha=.35,
                                        label="Age + Sex baseline")],
               loc="lower right", ncol=3, fontsize=7, bbox_to_anchor=(1, 1.035))
    fig.text(.01, -.075,
             "THE MEDIAN IS NOT THE VERDICT. It sits on the baseline whenever most of the grid is noise, while "
             "individual models are well above it \u2014 those are in B1.\nHollow marker = the BEST model at that K; "
             "the grey number under it is how many it is the best of, and a max over sixty beats a max over three "
             "for no reason but the sixty.\nThe middle row is the same question without that problem: the SHARE of models "
             "at that K that beat their own baseline.   Dashed = no model exists between those two K.",
             fontsize=7, color=INK2, ha="left", linespacing=1.6)
    fig.suptitle(f"B2.K  score vs the number of states  \u00b7  {', '.join(trees)}",
                 x=.01, ha="left", fontsize=10, color=INK, y=1.0)
    layout(fig, cfg)
    save(fig, "B2_K_curve", cfg)
    plt.show()
    return fig


def _trend(x, y, n_boot=500, seed=0, grid=60):
    """One straight trend and a 95% band, from the SAME bootstrap as every
    other interval in this notebook: resample the test subjects, refit, and
    take the percentiles at each x.

    A per-quantile median joined point to point was the first version. It is a
    staircase -- every step an artefact of where the bin edges fell -- and it
    reads as structure in the data rather than in the binning.
    """
    g = np.linspace(np.min(x), np.max(x), grid)
    line = np.polyval(np.polyfit(x, y, 1), g)
    rng = np.random.default_rng(seed)
    draws = np.full((n_boot, grid), np.nan)
    for i in range(n_boot):
        k = rng.integers(0, len(x), len(x))
        if len(np.unique(x[k])) > 1:
            draws[i] = np.polyval(np.polyfit(x[k], y[k], 1), g)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return g, line, lo, hi


def fig_scatter(pred, cfg, title, name="E1b_scatter", jitter=.18, n_boot=500):
    """E1b: predicted against observed, one panel per (target, condition, tree).

    WHAT IT CANNOT SHOW, AND WHY THERE IS NO IDENTITY LINE. `pred` is in the
    TRAINING instrument's units -- Cam-CAN's HADS -- and the y axis is the test
    cohort's ASR. The two are different questionnaires with different ranges
    and no linking design, so a y = x line would be drawing an agreement that
    no part of this analysis claims. Only the ORDER is comparable, which is
    what Spearman uses, so the only line here is the median observed score per
    fifth of the prediction: if the model ranks, that line rises.

    The observed scores are integers and pile up at the floor -- most of HCP
    is asymptomatic -- so a plain scatter would draw one black bar at y = 0.
    The y values carry uniform jitter of +/- `jitter`, which is a drawing
    device and is said so in the caption; the statistics use the untouched
    values.
    """
    trees = [t for t in ("bstm", "fcm") if t in set(pred["tree"])]
    tasks = [t for t in cfg.tasks if t in set(pred["task"])]
    labs = [l for l in cfg.targets if l in set(pred["phenotype"])]
    colour = dict(zip(list(cfg.tasks), TASK_COLOURS))
    marker = dict(zip(list(cfg.tasks), TASK_MARKERS))
    cols = [(lab, task) for lab in labs for task in tasks]
    if not cols or not trees:
        raise SystemExit("nothing to draw: pred holds "
                         f"trees={sorted(set(pred['tree']))}, "
                         f"tasks={sorted(set(pred['task']))}, "
                         f"targets={sorted(set(pred['phenotype']))}")
    rng = np.random.default_rng(0)
    # SHARED DOWN EACH COLUMN, both axes. The two rows are two models of the
    # SAME subjects on the same questionnaire, so a y axis that rescaled
    # between them would make a tighter spread look like a different outcome;
    # and both predict in the training instrument's units, so x is shared too.
    # Not shared ACROSS columns: those are different targets and conditions.
    fig, axes = plt.subplots(len(trees), len(cols), squeeze=False,
                             sharex="col", sharey="col",
                             figsize=_size(cfg, 2.6 * len(cols), 2.9 * len(trees)))
    for r, tree in enumerate(trees):
        for c, (lab, task) in enumerate(cols):
            ax = axes[r][c]
            d = pred[(pred["tree"] == tree) & (pred["task"] == task)
                     & (pred["phenotype"] == lab)]
            if not len(d):
                _nothing(ax)
                ax.set_xticks([]); ax.set_yticks([])
                continue
            x, y = d["pred"].to_numpy(float), d["y"].to_numpy(float)
            ax.scatter(x, y + rng.uniform(-jitter, jitter, len(y)), s=18,
                       marker=marker[task], color=colour[task], alpha=.55,
                       lw=.5, edgecolors=SURFACE, zorder=2)
            # ONE line and its interval. It summarises DIRECTION -- the two
            # axes are different questionnaires, so its slope is not a
            # quantity anyone should read.
            if len(np.unique(x)) > 1 and len(np.unique(y)) > 1:
                gx, gy, glo, ghi = _trend(x, y, n_boot=n_boot)
                ax.fill_between(gx, glo, ghi, color=INK2, alpha=.14, lw=0,
                                zorder=1)
                ax.plot(gx, gy, color=INK2, lw=1.6, zorder=3)
            rho = stats.spearmanr(x, y).statistic if len(np.unique(y)) > 1 else np.nan
            ax.text(.04, .96, f"ρ = {rho:+.2f}\nn = {len(y)}", transform=ax.transAxes,
                    va="top", ha="left", fontsize=7.5, color=INK)
            ax.tick_params(labelsize=7)
            if r == 0:
                ax.set_title(f"{lab}\n{task}", fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(f"{tree}\nobserved (test cohort)", fontsize=8)
            if r == len(trees) - 1:
                ax.set_xlabel("predicted (training units)", fontsize=8)
    fig.suptitle(title, x=.01, ha="left", fontsize=10, color=INK)
    fig.text(.01, -.02,
             f"line = trend with a 95% bootstrap band over the test subjects; it shows DIRECTION, and its slope is not a quantity to read · "
             f"y jittered ±{jitter:g} for legibility (the statistics use the untouched values) · "
             f"NO identity line: the axes are different questionnaires and only their ORDER is comparable",
             fontsize=7.5, color=INK2)
    layout(fig, cfg)
    save(fig, name, cfg)
    plt.show()


def group_differences(st, space, grp):
    """One row per (task, phenotype, variable): Cohen's d of the phenotype group vs Normal (pooled
    SD, unadjusted), with the covariate-adjusted test of Study.group_tests (p, and q = BH-FDR within
    each task x phenotype). Cells as p(j | i), occupancy and dynamics -- what the diagrams show."""
    from fmri_decomposition.supervised_model.hads import conditional
    rows = []
    for task in st.cfg.tasks:
        tab = st.table(space, task)
        m = st.groups(tab)
        dc = conditional(tab, space["K"]).reset_index(drop=True)
        for lab in st.cfg.targets:
            g = grp[(grp["task"] == task) & (grp["phenotype"] == lab)]
            for r in g.itertuples():
                if r.variable not in dc:
                    continue
                a = dc.loc[m[lab], r.variable].astype(float).dropna()
                b = dc.loc[m["Normal"], r.variable].astype(float).dropna()
                if len(a) < 2 or len(b) < 2:
                    continue
                sd = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
                rows.append(dict(task=task, phenotype=lab, block=r.block, variable=r.variable,
                                 d=(a.mean() - b.mean()) / sd if sd > 0 else np.nan,
                                 p=r.p, q=r.p_fdr, n_group=len(a), n_normal=len(b)))
    return pd.DataFrame(rows)


def fig_group_differences(gd, cfg, top_n=None, stars="q", min_d=0.2, name="group_differences",
                          show=True, only_marked=False):
    """Every brain-state variable, phenotype group vs Normal: one figure per phenotype, columns =
    tasks; horizontal bars = Cohen's d (colour = variable type), sorted; * / ** = q (or p) < .05 /
    .01 of the covariate-adjusted test; dashed lines at +-min_d (the Figure 5 threshold).
    top_n: only the top_n largest |d| per panel (None = every variable). only_marked: only the
    variables with a star (q, or p, < .05). d > 0: higher in the symptom group than in controls."""
    from fmri_decomposition.figures import state_names as sn
    tasks, figs = list(cfg.tasks), []
    for lab in cfg.targets:
        panels = {t: gd[(gd["phenotype"] == lab) & (gd["task"] == t)].dropna(subset=["d"]) for t in tasks}
        if only_marked:
            panels = {t: v[v[stars] < .05] for t, v in panels.items()}
        if top_n:
            panels = {t: v.loc[v["d"].abs().nlargest(top_n).index] for t, v in panels.items()}
        n = max([len(v) for v in panels.values()] + [1])
        fig, axes = plt.subplots(1, len(tasks), figsize=(7 * len(tasks), .9 + .17 * n), squeeze=False)
        for ax, t in zip(axes[0], tasks):
            v = panels[t].sort_values("d")
            y = np.arange(len(v))
            ax.barh(y, v["d"], color=[BLOCK_COLOUR.get(b, GREY) for b in v["block"]], height=.75, lw=0)
            for yy, (dd, s) in enumerate(zip(v["d"], v[stars])):
                if np.isfinite(s) and s < .05:
                    ax.text(dd + (.01 if dd >= 0 else -.01), yy, "**" if s < .01 else "*", va="center",
                            ha="left" if dd >= 0 else "right", fontsize=8, color=INK)
            for x in (-min_d, min_d):
                ax.axvline(x, color=MUTED, lw=.8, ls="--")
            ax.axvline(0, color=INK2, lw=.6)
            ax.set_yticks(y, [sn.var_label(x) if not str(x).startswith(("switch", "mean_", "entropy",
                              "dispersion", "n_", "switches")) else x for x in v["variable"]], fontsize=7)
            ax.set_ylim(-.7, max(len(v), 1) - .3)
            ax.set_xlabel("Cohen's d vs Normal  (← lower in the group · higher in the group →)")
            nn = (f" (n = {int(v['n_group'].iloc[0])} vs {int(v['n_normal'].iloc[0])})" if len(v) else "")
            ax.set_title(f"{t} · {lab}{nn}", fontsize=10)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        fig.legend(handles=[Patch(color=BLOCK_COLOUR[b], label=b) for b in ("cells", "occupancy", "dynamics")]
                   + [Line2D([], [], ls="none", label=f"* {stars} < .05, ** < .01 (adjusted for the covariates, "
                                                      f"FDR within panel); dashed: |d| = {min_d}")],
                   loc="lower center", ncol=4, fontsize=8)
        fig.tight_layout(rect=(0, .04, 1, 1))
        save(fig, f"{name}_{lab}", cfg)
        if show:
            plt.show()
        figs.append(fig)
    return figs


def fig_shap_dependence(deep, marks, cfg, top=2, name="shap_dependence", fontsize=9):
    """SHAP dependence plots of each panel's `top` highlighted features (marks hit, by rank), as
    shap.dependence_plot draws them, without the shap package: x = the feature's value per
    participant, y = its SHAP value, colour = the value of the other highlighted feature (for 2:
    the 1st coloured by the 2nd and the 2nd by the 1st). A vertical colour gradient along the
    trend means the two features interact in the model. Rows = tasks; columns = phenotype x feature.
    deep[(task, group)] = dict(X, S, names) (Study.full / Study.deep). Returns {(task, group, feature):
    interaction rho} -- the Spearman of what is left of the feature's SHAP once its own value is
    accounted for (cubic fit on x) with the other feature's value: ~0 = no interaction."""
    from fmri_decomposition.figures import state_names as sn
    tasks, groups = list(cfg.tasks), list(cfg.targets)
    fig, axes = plt.subplots(len(tasks), len(groups) * top, squeeze=False,
                             figsize=(3.4 * len(groups) * top, 3.2 * len(tasks)))
    out = {}
    for i, t in enumerate(tasks):
        for g_, g in enumerate(groups):
            dd = deep[t, g]
            names = list(dd["names"])
            hit = marks[(marks["task"] == t) & (marks["group"] == g) & marks["hit"]].sort_values("rank")
            feats = [v for v in hit["variable"] if v in names][:top]
            for k in range(top):
                ax = axes[i, g_ * top + k]
                if k >= len(feats):
                    ax.axis("off")
                    continue
                f = names.index(feats[k])
                o = names.index(feats[(k + 1) % len(feats)]) if len(feats) > 1 else f
                x, s, c = dd["X"][:, f], dd["S"][:, f], dd["X"][:, o]
                ok = np.isfinite(x) & np.isfinite(s) & np.isfinite(c)
                sc = ax.scatter(x[ok], s[ok], c=c[ok], cmap="coolwarm", s=10, lw=0, alpha=.8,
                                vmin=np.nanpercentile(c, 5), vmax=np.nanpercentile(c, 95))
                ax.axhline(0, color=MUTED if "MUTED" in globals() else "0.6", lw=.6, zorder=0)
                cb = fig.colorbar(sc, ax=ax, fraction=.05, pad=.02)
                cb.set_label(sn.var_label(names[o]), fontsize=fontsize)
                cb.ax.tick_params(labelsize=fontsize)
                rho = np.nan                                   # SHAP left after its own value, vs the other's value
                if ok.sum() > 5 and np.ptp(x[ok]) > 0:
                    z = (x[ok] - x[ok].mean()) / x[ok].std()
                    resid = s[ok] - np.polyval(np.polyfit(z, s[ok], 3), z)
                    rho = stats.spearmanr(resid, c[ok])[0]
                out[t, g, names[f]] = rho
                ax.set_xlabel(sn.var_label(names[f]), fontsize=fontsize)
                ax.set_ylabel("SHAP value", fontsize=fontsize)
                ax.set_title(f"{g} · {t} · #{int(hit['rank'].iloc[k])}  (interaction ρ {rho:+.2f})",
                             fontsize=fontsize, loc="left", gid="verbatim")
                ax.tick_params(labelsize=fontsize)
    fig.tight_layout()
    save(fig, name, cfg)
    plt.show()
    return out
