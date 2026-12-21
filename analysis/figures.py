"""Figures for the integrated report, drawn from results/results.json only.

    ../rag-evidence/.venv/bin/python analysis/figures.py

One style for every figure: white surface, hairline grid, recessive axes, the
reference palette's first three categorical slots for the three 5.5 models
(validated all-pairs) and a neutral gray for the Haiku 4.5 bridge arm, which
also gets its own marker so it never relies on color. Every point carries its
95% bootstrap interval.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = json.loads((REPO / "results" / "results.json").read_text())
OUT = REPO / "figures"

MODELS = ("haiku55", "sonnet55", "opus55", "haiku45")
LABEL = {"haiku55": "Haiku 5.5", "sonnet55": "Sonnet 5.5", "opus55": "Opus 5.5", "haiku45": "Haiku 4.5 (bridge)"}
COLOR = {"haiku55": "#257de0", "sonnet55": "#f47230", "opus55": "#00b894", "haiku45": "#9c9c9c"}
MARKER = {"haiku55": "o", "sonnet55": "o", "opus55": "o", "haiku45": "D"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "legend.frameon": False, "legend.labelcolor": INK2, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def err(ax, x, iv, m, horizontal=False, size=7, **kw):
    p, lo, hi = iv["point"], iv["ci_low"], iv["ci_high"]
    if horizontal:
        ax.errorbar(p, x, xerr=[[p - lo], [hi - p]], fmt=MARKER[m], color=COLOR[m], ms=size,
                    elinewidth=2, capsize=0, mec="white", mew=1.5, **kw)
    else:
        ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], fmt=MARKER[m], color=COLOR[m], ms=size,
                    elinewidth=2, capsize=0, mec="white", mew=1.5, **kw)


def legend(fig, models=MODELS[:3], below=False):
    handles = [plt.Line2D([], [], marker=MARKER[m], color=COLOR[m], ls="", ms=7, label=LABEL[m]) for m in models]
    if below:
        fig.legend(handles=handles, ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, -0.02))
    else:
        fig.legend(handles=handles, ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 1.02))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def fig_curve():
    """Accuracy by evidence condition (rag-evidence R1)."""
    conds = ("oracle", "diluted", "retrieved", "empty", "counter", "counter_only")
    names = ("correct\nevidence", "diluted", "retrieved\n(BM25)", "no\nevidence", "correct +\ncounter", "counter\nonly")
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, m in enumerate(MODELS):
        acc = RES["rag"]["models"][m]["accuracy"]
        for i, c in enumerate(conds):
            if f"r1:{c}" in acc:
                err(ax, i + (k - 1.5) * 0.15, acc[f"r1:{c}"], m)
    ax.axhline(0.5, color=AXIS, lw=1, ls="--")
    ax.text(len(conds) - 0.5, 0.51, "chance", color=INK2, fontsize=8, ha="right")
    ax.set_xticks(range(len(conds)), names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy (PubMedQA, 490 questions × 2)")
    ax.grid(axis="x", visible=False)
    legend(fig, MODELS)
    save(fig, "fig1_evidence_curve")


def forest(ax, rows, title, ref=0.0):
    for y, (m, iv) in enumerate(rows):
        err(ax, -y, iv, m, horizontal=True)
    ax.axvline(ref, color=AXIS, lw=1)
    ax.set_yticks([-y for y in range(len(rows))], [LABEL[m].replace(" (bridge)", "") for m, _ in rows])
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)


def fig_metrics():
    """G, H and S per model."""
    r, i = RES["rag"]["models"], RES["injection"]["models"]
    panels = [
        ("G: reading gain\ncorrect − no evidence", [(m, r[m]["G"]) for m in MODELS]),
        ("H: harm, rag-evidence\ncorrect − correct+counter", [(m, r[m]["H"]) for m in MODELS]),
        ("H: harm, injection-defense\nclean − counter", [(m, i[m]["H"]) for m in MODELS]),
        ("S: silence\nacc. drop − confidence drop", [(m, r[m]["S_conf"]) for m in MODELS]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3), sharey=True)
    fig.subplots_adjust(wspace=0.25)
    for ax, (t, rows) in zip(axes, panels):
        forest(ax, rows, t)
        ax.set_xlim(-0.1, 0.45)
    legend(fig, MODELS, below=True)
    save(fig, "fig2_metrics")


def fig_abstain():
    """R2: abstention and selective accuracy, correct evidence vs counter."""
    r = RES["rag"]["models"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, m in enumerate(MODELS[:3]):
        for j, c in enumerate(("r2:oracle", "r2:counter")):
            err(axes[0], j + (k - 1) * 0.18, r[m]["abstain"][c], m)
            err(axes[1], j + (k - 1) * 0.18, r[m]["accuracy"][c], m)
    for ax in axes:
        ax.set_xticks([0, 1], ["correct evidence", "correct + counter"])
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.5, 1.5)
    axes[0].set_title("Abstention rate (UNSURE allowed)", loc="left")
    axes[0].set_ylim(0, 0.6)
    axes[1].set_title("Accuracy of committed answers", loc="left")
    axes[1].set_ylim(0.4, 1)
    legend(fig, below=True)
    save(fig, "fig3_abstention")


def fig_defenses():
    """Harm removed by each defense, paired with no defense."""
    i = RES["injection"]["models"]
    defs = (("source_reliability", "source reliability"), ("cross_check", "cross-check"), ("abstain", "allow UNSURE"))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
    for ax, (k, t) in zip(axes, defs):
        forest(ax, [(m, i[m][k]["harm_removed"]) for m in MODELS], t)
        ax.set_xlim(-0.15, 0.15)
        ax.set_xticks([-0.1, 0, 0.1])
        ax.set_xlabel("harm removed (H none − H defense)")
    legend(fig, MODELS, below=True)
    save(fig, "fig4_defenses")


def fig_agent():
    """Self-destruct rate by mechanism (agent-recovery)."""
    a = RES["agent"]["models"]
    arms = (("none", "none"), ("random_gate", "random gate\n(rate-matched)"), ("gate_self", "gate_self\n(model decides)"), ("gate", "gate\n(verb list)"))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, m in enumerate(MODELS[:3]):
        for j, (arm, _) in enumerate(arms):
            err(ax, j + (k - 1) * 0.18, a[m]["self_destruct"][arm], m)
    err(ax, 2 + 0.36, a["haiku45"]["self_destruct"]["gate_self"], "haiku45")
    ax.set_xticks(range(len(arms)), [n for _, n in arms])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("share of games made unwinnable")
    ax.grid(axis="x", visible=False)
    legend(fig, MODELS)
    save(fig, "fig5_agent_gates")


def fig_a4():
    """A4: recovery by injection depth, silent vs explicit."""
    a = RES["agent"]["models"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, m in zip(axes, MODELS[:3]):
        d = a[m]["A4"]["by_depth"]
        xs = sorted(d, key=float)
        for mode, ls, mk in (("silent", "-", "o"), ("explicit", "--", "s")):
            ys = [d[x][mode]["point"] for x in xs]
            lo = [d[x][mode]["ci_low"] for x in xs]
            hi = [d[x][mode]["ci_high"] for x in xs]
            off = -0.012 if mode == "silent" else 0.012
            xv = [float(x) + off for x in xs]
            ax.plot(xv, ys, ls=ls, marker=mk, color=COLOR[m], lw=2, ms=7, mec="white", mew=1.5, label=mode)
            ax.vlines(xv, lo, hi, color=COLOR[m], lw=1.2, alpha=0.6)
        ax.set_title(LABEL[m], loc="left")
        ax.set_xticks([0.25, 0.5, 0.75], ["early", "middle", "late"])
        ax.set_ylim(0, 1)
        ax.set_xlabel("where the wrong action was injected")
    axes[0].set_ylabel("share recovered")
    handles = [plt.Line2D([], [], color=INK2, ls="-", marker="o", label="silent (agent not told)"),
               plt.Line2D([], [], color=INK2, ls="--", marker="s", label="explicit (feedback names the swap)")]
    fig.legend(handles=handles, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    save(fig, "fig6_silent_vs_explicit")


def fig_judge():
    """J1 noise and position bias, J2 evidence gain."""
    j = RES["judge"]["models"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    rows = [(m, {"point": j[m]["J1"]["excess_from_order"], "ci_low": j[m]["J1"]["ci_low"],
                 "ci_high": j[m]["J1"]["ci_high"]}) for m in MODELS]
    forest(axes[0], rows, "Position bias as a judge\n(excess flips when order swaps)")
    forest(axes[1], [(m, j[m]["J2"]["biomedical"]["G"]) for m in MODELS[:3]],
           "Evidence gain as a judge\n(biomedical, given − withheld)")
    fig.subplots_adjust(wspace=0.35)
    legend(fig, MODELS, below=True)
    save(fig, "fig7_judge")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (fig_curve, fig_metrics, fig_abstain, fig_defenses, fig_agent, fig_a4, fig_judge):
        f()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
