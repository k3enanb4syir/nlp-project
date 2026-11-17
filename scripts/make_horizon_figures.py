# scripts/make_horizon_figures.py
"""
Figures 4 and 5 of the Task 3 report (section 4.1, longer horizons), drawn from
results/horizon_bootstrap.csv and results/horizon_ic.csv in the project style.

Writes SVG (embedded in report/task3_report.html) and PNG (for pasting into a
document) to report/figures/, and prints the HTML rows of the horizon table.

Usage:
    python scripts/make_horizon_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import viz  # noqa: E402
from config import RESULTS_DIR  # noqa: E402

OUT = ROOT / "report" / "figures"
ORDER = [("cum", 1), ("cum", 3), ("del", 3), ("cum", 5), ("del", 5), ("cum", 7), ("del", 7)]
LABELS = ["h = 1\n(main)", "cum 3", "del 3", "cum 5", "del 5", "cum 7", "del 7"]
ENC = {"C-glove": "GloVe", "C-fasttext": "FastText", "C-finbert": "FinBERT", "C-sbert": "SBERT"}
TITLES = {"direction": "Direction", "large_move": "Large move"}
COLOR_A = "#9a9893"  # neutral grey: the baseline is a reference, not a series to compare hues with


def picked(boot: pd.DataFrame) -> pd.DataFrame:
    """One row per (kind, h, target): Model A's test MCC and the validation-picked C row."""
    a = boot[boot.row == "A"][["kind", "h", "target", "mcc_test"]].rename(columns={"mcc_test": "mcc_a"})
    c = boot[(boot.row != "A") & boot.best_on_val]
    return c.merge(a, on=["kind", "h", "target"])


def fmt(x: float, sign: bool = False) -> str:
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    return s.replace("-", "−")


def table_rows(p: pd.DataFrame) -> str:
    rows = []
    for (kind, h), label in zip(ORDER, LABELS):
        cells = [f"<td><b>{label.replace(chr(10), ' ')}</b></td>"]
        for target in ("direction", "large_move"):
            r = p[(p.kind == kind) & (p.h == h) & (p.target == target)].iloc[0]
            sig = r.ci_low > 0 or r.ci_high < 0
            mark = "<sup>†</sup>" if sig else ""
            cells += [
                f"<td class='num'>{fmt(r.mcc_a)}</td>",
                f"<td class='num'>{fmt(r.mcc_test)} <span class='muted'>({ENC[r.row]})</span></td>",
                f"<td class='num'>{fmt(r.d_mcc, True)}{mark} "
                f"<span class='muted'>[{fmt(r.ci_low, True)}, {fmt(r.ci_high, True)}]</span></td>",
            ]
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return "\n".join(rows)


def figure_dumbbell(p: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), sharey=True)
    x = np.arange(len(ORDER))
    for ax, target in zip(axes, ("direction", "large_move")):
        t = p[p.target == target].set_index(["kind", "h"]).loc[ORDER]
        ax.axvspan(-0.5, 0.5, color=viz.GRID, alpha=0.45, lw=0, zorder=0)
        ax.axhline(0, color=viz.TEXT_SECONDARY, lw=1, zorder=1)
        ax.vlines(x, t.mcc_a, t.mcc_test, color=viz.GRID, lw=2, zorder=2)
        ax.scatter(x, t.mcc_a, s=62, color=COLOR_A, edgecolor=viz.SURFACE, lw=1.5, zorder=3,
                   label="A: rates only")
        ax.scatter(x, t.mcc_test, s=62, color=viz.BLUE, edgecolor=viz.SURFACE, lw=1.5, zorder=4,
                   label="C picked on validation")
        ax.set_xticks(x, LABELS)
        ax.set_xlim(-0.5, len(ORDER) - 0.5)
        ax.set_title(TITLES[target])
        ax.tick_params(axis="x", length=0)
        if target == "large_move":
            i = ORDER.index(("cum", 5))
            ax.annotate("only CI above 0:\nA fell to −0.19,\ntext at 0.01",
                        xy=(i, t.mcc_a.iloc[i]), xytext=(i + 0.45, -0.2),
                        fontsize=8.5, color=viz.TEXT_SECONDARY, va="center",
                        arrowprops=dict(arrowstyle="-", color=viz.TEXT_SECONDARY, lw=0.8))
    axes[0].set_ylabel("test MCC")
    axes[0].set_ylim(-0.24, 0.26)
    axes[0].legend(loc="upper right", handletextpad=0.3)
    fig.suptitle("Test MCC by horizon: rates-only baseline vs the text model picked on validation",
                 x=0.01, ha="left", fontsize=11, fontweight="600")
    fig.tight_layout()
    return fig


def figure_ic(ic: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for split, color in (("train", viz.BLUE), ("test", viz.ORANGE)):
        s = ic[ic.split == split]
        obs = s.assign(a=s.ic.abs()).groupby("k").a.mean()
        n = s.groupby("k").n.first()
        noise = np.sqrt(2 / (np.pi * (n - 1)))  # E|rho| when there is no relationship at all
        ax.plot(obs.index, obs.values, color=color, lw=2, marker="o", markersize=5,
                markeredgecolor=viz.SURFACE, label=f"{split}: observed")
        ax.plot(noise.index, noise.values, color=color, lw=1.4, ls=(0, (4, 3)),
                label=f"{split}: pure noise (n = {n.iloc[0]})" if split == "train"
                else f"{split}: pure noise (n ≈ {int(n.mean())})")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("lag k (sessions between the news and the return)")
    ax.set_ylabel("mean |Spearman ρ|")
    ax.set_ylim(0, 0.115)
    ax.legend(loc="upper left", ncols=2, columnspacing=1.2)
    ax.set_title("Channel score vs return k sessions later, 28 channel × encoder pairs")
    fig.tight_layout()
    return fig


def main() -> None:
    viz.apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    boot = pd.read_csv(RESULTS_DIR / "horizon_bootstrap.csv")
    ic = pd.read_csv(RESULTS_DIR / "horizon_ic.csv")
    p = picked(boot)
    for name, fig in (("horizon_mcc", figure_dumbbell(p)), ("horizon_ic", figure_ic(ic))):
        fig.savefig(OUT / f"{name}.svg")
        fig.savefig(OUT / f"{name}.png", dpi=200)
        plt.close(fig)
        print("wrote", OUT / f"{name}.svg", "and .png")
    print("\n" + table_rows(p))


if __name__ == "__main__":
    main()
