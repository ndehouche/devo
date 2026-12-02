"""Figures from the benchmark and auxiliary results.

    python plots.py anytime      # gap to best known vs time, largest instance of each problem
                                 #   (needs results/gap and results/family)
    python plots.py devolution   # value and integrality of the population per generation
                                 #   (needs results/devolution.json and the benchmark results)
    python plots.py popsize      # gap at 10 s vs population size (needs results/popsize.json)
    python plots.py              # all three

Writes PDF, EPS and PNG files to figures/.
"""
import json, glob, collections, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from runner import at

OUT = "figures"
SANS = [f for f in ("Liberation Sans", "Arial", "Helvetica")
        if any(f == x.name for x in font_manager.fontManager.ttflist)] or ["DejaVu Sans"]
plt.rcParams.update({
    "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
    "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.5, "font.family": "sans-serif",
    "font.sans-serif": SANS, "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False})
if SANS[0] != "DejaVu Sans":
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": SANS[0], "mathtext.it": SANS[0] + ":italic"})

# method -> (colour, line style, marker); distinguishable in greyscale
STY = {"GA": ("#f47230", "-", "o"), "DGA+R": ("#257de0", "-", "^"), "DIVE+R": ("#00a884", "--", "D"),
       "MILP": ("#555555", ":", None), "DGA": ("#7a5cc4", "-.", "s")}
LAB = {"GA": "GA (best variant)", "DGA+R": "DGA+R", "DIVE+R": "DIVE+R (no population)",
       "MILP": "HiGHS B&C", "DGA": "DGA (pure)"}
MM = 1 / 25.4


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "eps", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300)
    print("wrote", f"{OUT}/{name}.*")


def load(dirs):
    by = collections.defaultdict(list)
    for d in dirs:
        for f in glob.glob(f"{d}/*.json"):
            with open(f) as fh:
                r = json.load(fh)
            by[r["instance"]].append(r)
    return by


def all_values(dirs):
    """instance -> every value found by any run (for the best known value)."""
    vals = collections.defaultdict(list)
    for inst, runs in load(dirs).items():
        vals[inst].extend(v for r in runs for (_, v) in r["trace"])
    return vals


def best_known(values, sense):
    return min(values) if sense == 1 else max(values)


def gap_curve(runs, m, ts, bk, sense):
    """mean gap (%) of method m at each time in ts; NaN while some run has no feasible solution."""
    mr = [r for r in runs if r["method"] == m]
    ys = []
    for t in ts:
        g = [at(r["trace"], t, sense) for r in mr]
        ys.append(np.nan if (not g or any(v is None for v in g)) else np.mean([100 * abs(v - bk) / abs(bk) for v in g]))
    return np.array(ys)


def anytime():
    by = load(["results/gap", "results/family"])
    sel = [("gapD_80x800_s2", "GAP type D, 80$\\times$800"), ("gapE_40x400_s2", "GAP type E, 40$\\times$400"),
           ("mrgap_40x400_K3_s1", "MRGAP 40$\\times$400, 3 resources"),
           ("mmkp_500x10_R10_s1", "MMKP 500 groups, 10 resources"),
           ("cpmp_n200_p20_s1", "CPMP $n=200$, $p=20$"), ("sscflp_80x400_r3_s1", "SSCFLP 80$\\times$400")]
    fig, axs = plt.subplots(2, 3, figsize=(174 * MM, 4.6))
    ts = np.geomspace(0.2, 30, 70)
    for ax, (k, title) in zip(axs.flat, sel):
        runs = by[k]
        sense = runs[0]["sense"]
        bk = best_known([v for r in runs for (_, v) in r["trace"]], sense)
        # GA curve = the GA variant with the smaller final mean gap on this instance
        gas = [m for m in ("GA", "GA+") if any(r["method"] == m for r in runs)]
        fin = {m: gap_curve(runs, m, [30], bk, sense)[0] for m in gas}
        gbest = min(fin, key=lambda m: np.inf if np.isnan(fin[m]) else fin[m])
        for m in ["GA", "DGA+R", "DIVE+R", "MILP"]:
            y = gap_curve(runs, gbest if m == "GA" else m, ts, bk, sense)
            c, ls, mk = STY[m]
            ax.plot(ts, y, color=c, ls=ls, lw=1.6, marker=mk, markevery=14, ms=4, label=LAB[m],
                    markeredgecolor="white", markeredgewidth=0.6)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("gap to best known (%)")
        top = np.nanmax(gap_curve(runs, gbest, ts, bk, sense)[ts > 1])
        ax.set_ylim(0, max(1.0, 1.15 * top))
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "anytime")


def devolution():
    with open("results/devolution.json") as fh:
        D = json.load(fh)
    vals = all_values(["results/family", "results/gap", "results/scoping"])
    fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 3.0))
    for k, lab, c, ls in [("cpmp_n100_p10_s1", "CPMP $n=100$ (feasible at stop)", "#257de0", "-"),
                          ("mrgap_20x200_K3_s1", "MRGAP 20$\\times$200 (all children lethal)", "#f47230", "--"),
                          ("gapD_20x200_s1", "GAP D 20$\\times$200 (all children lethal)", "#00a884", "-.")]:
        dv = D[k]["dev"]
        bk = best_known(vals[k], D[k]["sense"])
        g = [d[1] for d in dv]
        axs[0].plot(g, [100 * (d[4] - bk) / bk for d in dv], color=c, ls=ls, lw=1.6, marker="o", ms=3, label=lab)
        axs[1].plot(g, [100 * d[5] for d in dv], color=c, ls=ls, lw=1.6, marker="o", ms=3, label=lab)
    axs[0].axhline(0, color="#444", lw=0.8)
    axs[0].set_xlabel("generation")
    axs[0].set_ylabel("best LP value vs best known (%)")
    axs[0].set_title("(a) value of the best individual", fontsize=8, loc="left")
    axs[1].set_xlabel("generation")
    axs[1].set_ylabel("integral variables (%)")
    axs[1].set_title("(b) mean integrality of the population", fontsize=8, loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "devolution")


def popsize():
    with open("results/popsize.json") as fh:
        R = json.load(fh)
    vals = all_values(["results/family"])
    for r in R:
        vals[r["inst"]].append(r["v"])
    fig, ax = plt.subplots(figsize=(84 * MM, 2.7))
    xs = [0, 2, 4, 8, 12, 24]          # 0 = DIVE+R, plotted at size 1
    xpos = [1, 2, 4, 8, 12, 24]
    for k, lab, c, ls, mk in [("mrgap_20x200_K3_s1", "MRGAP 20$\\times$200", "#f47230", "-", "o"),
                              ("cpmp_n100_p10_s1", "CPMP $n=100$", "#257de0", "--", "^"),
                              ("mmkp_250x10_R10_s1", "MMKP 250", "#00a884", "-.", "D")]:
        sense = [r for r in R if r["inst"] == k][0]["sense"]
        bk = best_known([v for v in vals[k] if v is not None], sense)
        y = [np.mean([100 * abs(r["v"] - bk) / abs(bk) for r in R if r["inst"] == k and r["pop"] == p]) for p in xs]
        ax.plot(xpos, y, color=c, ls=ls, marker=mk, ms=4, lw=1.6, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xpos)
    ax.set_xticklabels(["1\n(dive)", "2", "4", "8", "12", "24"])
    ax.set_xlabel("population size")
    ax.set_ylabel("gap to best known at 10 s (%)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "popsize")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("anytime", anytime), ("devolution", devolution), ("popsize", popsize)]:
        if which in (name, "all"):
            fn()
