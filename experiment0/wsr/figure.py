"""Figure 1: share of networks classified correctly per model and median thinking tokens, at each model's release date."""
import datetime as dt

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from . import config as C

TIERS = ["Haiku", "Sonnet", "Opus", "Fable"]
TIER_COLOR = {"Haiku": "#257de0", "Sonnet": "#f47230", "Opus": "#00b894", "Fable": "#f2a600"}
TIER_MARKER = {"Haiku": "o", "Sonnet": "s", "Opus": "^", "Fable": "D"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
CM = 1 / 2.54
RC = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
      "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
      "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
      "xtick.major.size": 2.5, "ytick.major.size": 2.5, "savefig.dpi": 300}
# label offsets (points) and alignment per model
LABEL_OFF = {"Opus 5": (-4, 0, "right"), "Opus 5.5": (0, 7, "center"), "Opus 4.8": (-4, 0, "right"), "Fable 5": (-4, 0, "right"),
             "Sonnet 4.6": (5, 3, "left"), "Sonnet 5.5": (-4, 0, "right"), "Sonnet 5": (-4, 0, "right"), "Haiku 5.5": (5, 6, "left"),
             "Fable 5.2": (0, 7, "center"), "Fable 5.1": (-4, 0, "right")}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.4, zorder=0); ax.set_axisbelow(True)


def _point(ax, x, y, hi, tier, filled):
    c = TIER_COLOR[tier]
    if hi is not None and hi > y:
        ax.plot([x, x], [y, hi], color=c, linewidth=0.9, linestyle=(0, (1.5, 1)), zorder=2)
    ax.plot([x], [y], marker=TIER_MARKER[tier], markersize=4.2, linestyle="none", markerfacecolor=c if filled else "white",
            markeredgecolor=c, markeredgewidth=0.9, zorder=3)


def _half(ax, x, y, tier):
    c = TIER_COLOR[tier]
    ax.plot([x], [y], marker=TIER_MARKER[tier], markersize=4.6, linestyle="none", fillstyle="right", markerfacecolor=c,
            markerfacecoloralt="white", markeredgecolor=c, markeredgewidth=0.7, zorder=3)


def figure1(V, paths):
    """V: per model dict(std, ctl, direct, right, th_std, th_ctl, th_var) as from analysis.figure1_values."""
    plt.rcParams.update(RC)
    dates = {label: date for label, _, date in C.MODELS}
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(9 * CM, 7 * CM), gridspec_kw=dict(height_ratios=[1.15, 1], hspace=0.12))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.85, bottom=0.12)
    dodge = dt.timedelta(days=4.5)
    for mo in C.MODEL_LABELS:
        t = dt.datetime.strptime(dates[mo], "%Y-%m-%d") + dt.timedelta(days=10 if mo == "Haiku 5.5" else 0)
        tier = mo.split()[0]; c = TIER_COLOR[tier]; v = V[mo]
        xs, xc, xv = mdates.date2num(t - dodge), mdates.date2num(t), mdates.date2num(t + dodge)
        y_std = v["std"] / 12
        _point(a1, xs, y_std, None, tier, True)
        _half(a1, xc, v["ctl"] / 12, tier)
        _point(a1, xv, v["direct"] / 12, v["right"] / 12, tier, False)
        _point(a2, xs, max(v["th_std"], 1), None, tier, True)
        _half(a2, xc, max(v["th_ctl"], 1), tier)
        _point(a2, xv, max(v["th_var"], 1), None, tier, False)
        dx, dy, ha = LABEL_OFF.get(mo, (0, 7, "center"))
        short = mo.replace("Haiku ", "H").replace("Sonnet ", "S").replace("Opus ", "O").replace("Fable ", "F")
        a1.annotate(short, (xs, y_std), xytext=(dx, dy), textcoords="offset points", fontsize=5.5, ha=ha, va="center", color=c)
    a1.set_ylim(-0.04, 1.04); a1.set_yticks([0, .25, .5, .75, 1]); a1.set_yticklabels(["0", ".25", ".5", ".75", "1"]); a1.set_ylabel("correct")
    a2.set_yscale("log"); a2.set_ylim(250, 1.5e5); a2.set_ylabel("thinking tok./run\n(median)", linespacing=0.9)
    for a in (a1, a2):
        _style(a)
    a2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10])); a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    a2.set_xlim(mdates.date2num(dt.datetime(2025, 9, 1)), mdates.date2num(dt.datetime(2026, 12, 20))); a2.set_xlabel("release date", labelpad=1)
    h = [Line2D([], [], marker="o", ls="none", ms=4, mfc=MUTED, mec=MUTED, label="standard game"),
         Line2D([], [], marker="o", ls="none", ms=4, fillstyle="right", mfc=MUTED, mfcalt="white", mec=MUTED, label="control (permuted)"),
         Line2D([], [], marker="o", ls="none", ms=4, mfc="white", mec=MUTED, label="counterfactual variant")]
    h2 = [Line2D([], [], marker=TIER_MARKER[t], ls="none", ms=4, mfc=TIER_COLOR[t], mec=TIER_COLOR[t], label=t) for t in TIERS]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, handletextpad=0.05, columnspacing=0.8, bbox_to_anchor=(0.55, 1.01), fontsize=6.0)
    fig.legend(handles=h2, loc="upper center", ncol=4, frameon=False, handletextpad=0.05, columnspacing=0.8, bbox_to_anchor=(0.55, 0.955), fontsize=6.0)
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
