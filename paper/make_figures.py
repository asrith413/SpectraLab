"""Draw the paper's figures. Usage: python make_figures.py <scored windows .npz> (run from the SpectraLab repository root)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, ".")
from packages.rf_core import pattern_fit as pf, research_data as rd
from packages.rf_core.core import normalize, symbol_map

OUT = Path(__file__).parent
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#dddddd"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.edgecolor": MUTED, "axes.linewidth": .6, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42, "legend.fontsize": 8})


def save(fig, name):
    fig.savefig(OUT/f"{name}.pdf")
    fig.savefig(OUT/f"{name}.png", dpi=200)
    plt.close(fig)


def diagram():
    fig, ax = plt.subplots(figsize=(7.1, 2.05))
    ax.set(xlim=(0, 100), ylim=(0, 30)); ax.axis("off"); fig.subplots_adjust(0, 0, 1, 1)
    def box(x, y, w, h, text, new=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.8", lw=1.1 if new else .7,
                                    ec=BLUE if new else MUTED, fc="#eaf3fd" if new else "white"))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=7.6, linespacing=1.15)
    def arrow(*points):
        for a, b in zip(points, points[1:-1]):
            ax.plot(*zip(a, b), color=INK, lw=.8, solid_capstyle="round")
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=7, lw=.8, color=INK, shrinkA=0, shrinkB=0))
    box(1, 11.5, 11, 7, "I/Q window\n512 samples")
    box(18, 22, 18, 7, "Two classifiers,\naveraged output")
    box(18, 11.5, 18, 7, "Matched filter,\nplain symbol timing")
    box(41.5, 11.5, 15, 7, "Blind echo\ncorrection", True)
    box(18, 1, 38.5, 7, "Noise level and echo strength\nfrom the spectrum", True)
    box(62, 11.5, 15, 7, "Misfit to the\nassigned pattern", True)
    box(82, 11.5, 17, 7, "Compare with known\nwindows in the\nsame conditions", True)
    arrow((12, 15), (18, 15)); arrow((15, 15), (15, 25.5), (18, 25.5)); arrow((15, 15), (15, 4.5), (18, 4.5))
    arrow((36, 15), (41.5, 15)); arrow((56.5, 15), (62, 15)); arrow((77, 15), (82, 15))
    arrow((38.7, 15), (38.7, 20.3), (65.5, 20.3), (65.5, 18.5))
    arrow((36, 25.5), (71.5, 25.5), (71.5, 18.5)); arrow((56.5, 4.5), (90.5, 4.5), (90.5, 11.5))
    ax.text(53.5, 26.2, "assigned type", ha="center", va="bottom", fontsize=7.2, color=MUTED)
    ax.text(52, 20.8, "uncorrected symbols", ha="center", va="bottom", fontsize=7.2, color=MUTED)
    ax.text(90.5, 25.5, "Known type\nor \"unknown\"", ha="center", va="center", fontsize=7.6)
    arrow((90.5, 18.5), (90.5, 22.8))
    save(fig, "fig1-overview")


def constellations():
    snrs, rd.SNRS = rd.SNRS, (18,)
    windows, labels = {}, ("16QAM", "64QAM")
    for label in labels:
        iq, _, _ = rd.phase_windows(515, {"illustration": 101}, 512, ["rayleigh"], labels=(label,))
        windows[label] = normalize(iq)[0]
    rd.SNRS = snrs
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 3.6), sharex=True, sharey=True)
    grid = symbol_map("16QAM")
    for row, label in zip(axes, labels):
        filtered = pf.matched(windows[label])
        versions = pf.plain_symbols(filtered), pf.corrected_symbols(filtered)
        score = pf.misfit(versions[1], "16QAM")
        chosen = np.argsort(score)[len(score)//2]  # The window with the median corrected misfit.
        for ax, symbols, title in zip(row, versions, ("before correction", "after correction")):
            y = symbols[chosen:chosen+1]
            offset, angle = pf.carrier_offset(y, 4, pf.MAX_OFFSET)
            y = (y*np.exp(-1j*(2*np.pi*offset*np.arange(y.shape[1])+(angle-np.angle((grid**4).mean()))/4)))[0]
            scale = min(pf.SCALES, key=lambda a: (np.abs(y[:, None]-a*grid)**2).min(1).mean())
            ax.scatter(y.real, y.imag, s=9, color=BLUE, lw=0, zorder=2)
            ax.scatter(scale*grid.real, scale*grid.imag, s=26, marker="+", color=ORANGE, lw=1, zorder=3)
            ax.set_title(f"{label}, {title}\nmisfit {pf.misfit(symbols[chosen:chosen+1], '16QAM')[0]:.3f}", linespacing=1.2)
            ax.set(xlim=(-1.75, 1.75), ylim=(-1.75, 1.75), aspect="equal", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
            ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]: ax.set_xlabel("In-phase")
    for ax in axes[:, 0]: ax.set_ylabel("Quadrature")
    fig.tight_layout(pad=.3, h_pad=.8)
    save(fig, "fig2-constellations")


def by_snr(path):
    z = np.load(path); label, snr = z["label"], z["snr"]; levels = np.unique(snr)
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 3.3), sharex=True, sharey=True)
    panels = {"64QAM (unknown)": ("64QAM",), "4PAM (unknown)": ("4PAM",), "8PSK and 16PSK (unknown)": ("8PSK", "16PSK"),
              "Known types (false alarms)": rd.CLASSES}
    for ax, (title, names) in zip(axes.ravel(), panels.items()):
        for name, color, marker, text in (("v8_pair", ORANGE, "s", "Reference"), ("pattern", BLUE, "o", "Proposed")):
            values = [100*z[name+"_flagged"][np.isin(label, names) & (snr == q)].mean() for q in levels]
            ax.plot(levels, values, color=color, marker=marker, ms=4, lw=1.5, label=text, mec="white", mew=.5, clip_on=False, zorder=3)
        ax.set_title(title); ax.set(ylim=(0, 100), yticks=range(0, 101, 25), xticks=levels)
        ax.grid(axis="y", color=GRID, lw=.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    axes[1, 1].axhline(10, color=MUTED, lw=.8, ls=(0, (4, 3))); axes[1, 1].text(18, 16, "10% target", ha="right", color=MUTED, fontsize=7.5)
    for ax in axes[1]: ax.set_xlabel("SNR (dB)")
    for ax in axes[:, 0]: ax.set_ylabel("Flagged (%)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(pad=.3, h_pad=.9, rect=(0, 0, 1, .94))
    fig.legend(handles[::-1], names[::-1], loc="upper center", ncol=2, frameon=False, borderaxespad=.1)
    save(fig, "fig3-snr")


if __name__ == "__main__":
    diagram(); constellations(); by_snr(sys.argv[1])
