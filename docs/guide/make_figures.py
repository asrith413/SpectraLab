"""Draw the project guide's figures and compute its worked example.

Usage, from the repository root: python docs/guide/make_figures.py <extracted v8-pair-confirmation folder>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, ".")
from packages.rf_core import noise_cutoff, pattern_fit as pf, research_data as rd
from packages.rf_core.core import normalize, symbol_map
from packages.rf_core.model_pair import SavedModel
from scripts.run_v9_confirmation import draw

OUT = Path(__file__).parent/"images"
BLUE, ORANGE, INK, MUTED, GRID, PALE = "#257de0", "#f47230", "#191919", "#666666", "#dddddd", "#eaf3fd"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 9,
                     "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": MUTED,
                     "axes.linewidth": .6, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(OUT/f"{name}.png", dpi=210, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)


class Diagram:
    def __init__(self, height, width=100):
        self.fig, self.ax = plt.subplots(figsize=(7.1, 7.1*height/width))
        self.ax.set(xlim=(-.5, width+.5), ylim=(0, height)); self.ax.axis("off"); self.fig.subplots_adjust(0, 0, 1, 1)

    def box(self, x, y, w, h, text, hot=False, size=8.4):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.9", lw=1.1 if hot else .7,
                                         ec=BLUE if hot else MUTED, fc=PALE if hot else "white"))
        self.ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=size, linespacing=1.25)

    def arrow(self, *points, style="-|>"):
        for a, b in zip(points, points[1:-1]):
            self.ax.plot(*zip(a, b), color=INK, lw=.9, solid_capstyle="round")
        self.ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle=style, mutation_scale=8, lw=.9, color=INK, shrinkA=0, shrinkB=0))

    def note(self, x, y, text, **kw):
        self.ax.text(x, y, text, fontsize=kw.pop("size", 7.8), color=MUTED, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), linespacing=1.25, **kw)


def windows(label, channel, snr, seed=515, length=512):
    iq, _, rows = rd.phase_windows(seed, {"illustration": 1}, length, [channel], labels=(label,))
    return normalize(iq)[0][[row["snr"] == snr for row in rows]]


def align(symbols, label):
    points, order = symbol_map(label), pf.ORDERS.get(label, 4)
    offset, angle = pf.carrier_offset(symbols, order, pf.MAX_OFFSET)
    return (symbols*np.exp(-1j*(2*np.pi*offset*np.arange(symbols.shape[1])+(angle-np.angle((points**order).mean()))/order)))[0]


def scatter(ax, z, title, limit=1.75, points=None):
    ax.scatter(z.real, z.imag, s=9, color=BLUE, lw=0, zorder=2)
    if points is not None:
        ax.scatter(points.real, points.imag, s=30, marker="+", color=ORANGE, lw=1.1, zorder=3)
    ax.set_title(title, linespacing=1.25)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", xticks=[-1, 0, 1], yticks=[-1, 0, 1])


def signal_views():
    iq = windows("QPSK", "awgn", 18)
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), width_ratios=(1.7, 1, 1))
    n = np.arange(80)
    axes[0].plot(n, iq[0, 0, :80], color=BLUE, lw=1.4, label="I"); axes[0].plot(n, iq[0, 1, :80], color=ORANGE, lw=1.4, label="Q")
    axes[0].set(title="The received I and Q values over time", xlabel="Sample number", ylabel="Amplitude", ylim=(-2.1, 2.6))
    axes[0].legend(ncol=2, loc="upper right", handlelength=1.3)
    raw = iq[0, 0]+1j*iq[0, 1]
    scatter(axes[1], raw, "Every sample on the I/Q plane", 2.1)
    scatter(axes[2], align(pf.plain_symbols(pf.matched(iq)), "QPSK"), "One point per symbol,\nafter cleaning up", 2.1)
    for ax in axes[1:]: ax.set(xlabel="I"); ax.set_ylabel("Q", labelpad=0)
    fig.tight_layout(pad=.4, w_pad=1); save(fig, "signal-views")


def constellations():
    roles = [("BPSK", "known"), ("QPSK", "known"), ("16QAM", "known"), ("8PAM", "extra, training only"), ("32QAM", "extra, training only"),
             ("4PAM", "unknown"), ("64QAM", "unknown"), ("8PSK", "unknown"), ("16PSK", "unknown")]
    colors = {"known": BLUE, "unknown": ORANGE, "extra, training only": MUTED}
    fig, axes = plt.subplots(2, 5, figsize=(7.1, 3.2))
    for ax, (label, role) in zip(axes.ravel(), roles):
        z = rd.constellation(label)
        ax.axhline(0, color=GRID, lw=.6, zorder=0); ax.axvline(0, color=GRID, lw=.6, zorder=0)
        ax.scatter(z.real, z.imag, s=13, color=colors[role], lw=0)
        ax.set_title(f"{label}\n{role}", linespacing=1.25, fontsize=8.6)
        ax.set(xlim=(-1.65, 1.65), ylim=(-1.65, 1.65), aspect="equal", xticks=[], yticks=[])
        ax.spines[["left", "bottom"]].set_visible(False)
    axes[1, 4].axis("off")
    fig.tight_layout(pad=.3, h_pad=.8, w_pad=.6); save(fig, "constellations")


def noise_and_echo():
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 5))
    grid = symbol_map("16QAM")
    for ax, snr in zip(axes[0], (18, 6, -6)):
        scatter(ax, align(pf.plain_symbols(pf.matched(windows("16QAM", "awgn", snr))), "16QAM"), f"16QAM, plain noise, {snr} dB", 2.1, grid*(.98 if snr > 6 else .9 if snr > 0 else .6))
    for ax, name, title in zip(axes[1], ("awgn", "rician", "rayleigh"), ("no echoes", "mild echoes", "strong echoes")):
        scatter(ax, align(pf.plain_symbols(pf.matched(windows("QPSK", name, 18, seed=521))), "QPSK"), f"QPSK, 18 dB, {title}", 2.1, symbol_map("QPSK"))
    for ax in axes[:, 0]: ax.set_ylabel("Q")
    for ax in axes[1]: ax.set_xlabel("I")
    fig.tight_layout(pad=.4, h_pad=1.2); save(fig, "noise-and-echo")


def correction():
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.25), sharey=True)
    grid = symbol_map("16QAM")
    for pair, label in zip((axes[:2], axes[2:]), ("16QAM", "64QAM")):
        iq, _, rows = rd.phase_windows(515, {"illustration": 101}, 512, ["rayleigh"], labels=(label,))
        filtered = pf.matched(normalize(iq)[0][[row["snr"] == 18 for row in rows]])
        versions = pf.plain_symbols(filtered), pf.corrected_symbols(filtered)
        score = pf.misfit(versions[1], "16QAM"); chosen = np.argsort(score)[len(score)//2]
        for ax, symbols, title in zip(pair, versions, ("before", "after")):
            y = align(symbols[chosen:chosen+1], "16QAM")
            scale = min(pf.SCALES, key=lambda a: (np.abs(y[:, None]-a*grid)**2).min(1).mean())
            scatter(ax, y, f"{label}, {title}\nmisfit {pf.misfit(symbols[chosen:chosen+1], '16QAM')[0]:.3f}", 1.75, scale*grid)
            ax.set_xlabel("I")
    axes[0].set_ylabel("Q"); fig.tight_layout(pad=.3, w_pad=.6); save(fig, "echo-correction")


def results():
    z = np.load("docs/benchmarks/v9/flagged-windows.npz"); label, snr, channel = z["label"], z["snr"], z["channel"]
    series = (("v8_pair", ORANGE, "Two-model pair"), ("pattern", BLUE, "Pattern detector"))
    fig, ax = plt.subplots(figsize=(7.1, 2.7)); names = ["64QAM", "4PAM", "8PSK", "16PSK", "Known signals\n(false alarms)"]
    for offset, (key, color, text) in zip((-.19, .19), series):
        values = [100*z[key+"_flagged"][label == n].mean() for n in names[:4]]+[100*z[key+"_flagged"][np.isin(label, rd.CLASSES)].mean()]
        ax.bar(np.arange(5)+offset, values, .35, color=color, label=text)
        for x, v in enumerate(values): ax.text(x+offset, v+1.3, f"{v:.0f}", ha="center", fontsize=8.4)
    ax.axhline(10, color=MUTED, lw=.8, ls=(0, (4, 3)), zorder=3); ax.text(5.02, 11.3, "10% target", ha="right", fontsize=8, color=MUTED)
    ax.set(xticks=range(5), xticklabels=names, ylabel="Flagged as unknown (%)", ylim=(0, 80), xlim=(-.5, 5.05)); ax.grid(axis="y", color=GRID, lw=.5)
    ax.tick_params(axis="x", length=0, colors=INK); ax.legend(ncol=2, loc="upper right"); fig.tight_layout(pad=.4); save(fig, "results-by-type")

    levels = np.unique(snr); fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.35), sharey=True)
    panels = {"64QAM": ("64QAM",), "4PAM": ("4PAM",), "8PSK and 16PSK": ("8PSK", "16PSK"), "Known (false alarms)": rd.CLASSES}
    for ax, (title, group) in zip(axes, panels.items()):
        for key, color, text in series:
            ax.plot(levels, [100*z[key+"_flagged"][np.isin(label, group) & (snr == q)].mean() for q in levels], color=color, lw=1.7,
                    marker="s" if key == "v8_pair" else "o", ms=4.5, mec="white", mew=.5, label=text, clip_on=False, zorder=3)
        ax.set(title=title, xticks=levels, ylim=(0, 100), xlabel="SNR (dB)"); ax.grid(axis="y", color=GRID, lw=.5)
    axes[0].set_ylabel("Flagged (%)"); axes[3].axhline(10, color=MUTED, lw=.8, ls=(0, (4, 3)))
    handles, texts = axes[0].get_legend_handles_labels(); fig.tight_layout(pad=.4, rect=(0, 0, 1, .92))
    fig.legend(handles, texts, loc="upper center", ncol=2, borderaxespad=.1); save(fig, "results-by-snr")


def diagrams():
    d = Diagram(15)
    for x, text, hot in ((0, "Radio signal\n(I/Q samples)", 0), (21, "Name it as one of\nthe known types", 0), (45, "Check how well it\nfits that type", 1), (69, "Compare with a\ncutoff", 0)):
        d.box(x, 3.5, 17 if x else 16, 8, text, hot)
    for a, b in ((16, 21), (38, 45), (62, 69)): d.arrow((a, 7.5), (b, 7.5))
    d.arrow((86, 8.6), (91, 11.6)); d.arrow((86, 6.4), (91, 3.4)); d.note(95.3, 12, "Known type", size=8.4); d.note(95.3, 3, "Unknown", size=8.4); save(d.fig, "idea")

    d = Diagram(25)
    top = ("Random symbols\nof one type", "Pulse shaping\n(4 samples/symbol)", "Random gain, phase\nand carrier offset", "Echo channel\n(none, mild, strong)")
    for i, text in enumerate(top): d.box(i*26, 15, 21.5, 8, text)
    for i in range(3): d.arrow((i*26+21.5, 19), (i*26+26, 19))
    bottom = ("Add noise at six levels\n(-12 to 18 dB)", "Divide by the\nwindow's own power", "512-sample window\nready for the detector")
    for i, text in enumerate(bottom): d.box(78-i*28, 2, 21.5, 8, text, i == 2)
    d.arrow((88.7, 15), (88.7, 10)); d.arrow((78, 6), (71.5, 6)); d.arrow((50, 6), (43.5, 6)); save(d.fig, "simulator")

    d = Diagram(34)
    d.box(0, 20, 11, 9, "I/Q input\n2 x 512")
    for i, k in enumerate((3, 5, 7)): d.box(16, 27.2-i*5.2, 15, 4.2, f"Filters, width {k}", size=8)
    for y in (29.3, 24.1, 18.9): d.arrow((11, 24.5), (16, y)); d.arrow((31, y), (36, 24.5))
    for x, w, text in ((36, 13, "Residual\nblock\n(48 channels)"), (53, 13, "Residual\nblock\n(64 channels)"), (70, 13, "Channel gate,\nthen time gate"), (87, 13, "Average and\nspread over\ntime")): d.box(x, 19, w, 11, text, size=8)
    for x in (49, 66, 83): d.arrow((x, 24.5), (x+4, 24.5))
    d.arrow((93.5, 19), (93.5, 12)); d.box(80, 3, 20, 9, "64 numbers that\nsummarise the signal\n(embedding)", True, 8)
    d.box(53, 3, 20, 9, "Class scores\nBPSK, QPSK, 16QAM", True, 8); d.arrow((80, 7.5), (73, 7.5))
    d.box(20, 3, 26, 9, "Symbol strengths (19 numbers)\nadded only in the second model", False, 8); d.arrow((33, 12), (33, 14.7), (86, 14.7), (86, 12)); save(d.fig, "spectranet")

    d = Diagram(24)
    for y, name, target, hot in ((13.5, "Autoencoder (AE)", "Trained to match the\nnoisy input itself", 0), (1.5, "Denoising autoencoder (DAE)", "Trained to match the\nclean signal", 1)):
        d.box(0, y, 14, 8.5, "Noisy signal"); d.box(20, y, 14, 8.5, "Encoder\n(compress)"); d.box(40, y, 14, 8.5, "Decoder\n(rebuild)"); d.box(60, y, 14, 8.5, "Rebuilt signal"); d.box(80, y, 20, 8.5, target, hot)
        for x in (14, 34, 54): d.arrow((x, y+4.2), (x+6, y+4.2))
        d.arrow((74, y+4.2), (80, y+4.2), style="<|-|>"); d.note(37, y+9.7, name, size=8.6)
    save(d.fig, "autoencoders")

    d = Diagram(32)
    d.box(1, 12, 11, 8, "I/Q window\n512 samples"); d.box(18, 23, 18, 8, "Two classifiers,\naveraged output"); d.box(18, 12, 18, 8, "Matched filter,\nplain symbol timing")
    d.box(41.5, 12, 15, 8, "Blind echo\ncorrection", 1); d.box(18, 1, 38.5, 8, "Noise level and echo strength,\nboth from the spectrum", 1); d.box(62, 12, 15, 8, "Misfit to the\nnamed pattern", 1)
    d.box(82, 11, 17, 10, "Rank among known\nsignals in the same\nconditions", 1, 8)
    d.arrow((12, 16), (18, 16)); d.arrow((15, 16), (15, 27), (18, 27)); d.arrow((15, 16), (15, 5), (18, 5)); d.arrow((36, 16), (41.5, 16)); d.arrow((56.5, 16), (62, 16)); d.arrow((77, 16), (82, 16))
    d.arrow((38.7, 16), (38.7, 21.4), (65.5, 21.4), (65.5, 20)); d.arrow((36, 27), (71.5, 27), (71.5, 20)); d.arrow((56.5, 5), (90.5, 5), (90.5, 11))
    d.note(53.5, 28.4, "named type"); d.note(52, 22.7, "uncorrected symbols"); d.ax.text(90.5, 28, "Known type\nor \"unknown\"", ha="center", va="center", fontsize=8.6)
    d.arrow((90.5, 21), (90.5, 25.3)); save(d.fig, "detector")

    d = Diagram(43)
    d.box(0, 32, 22, 9, "Public demo\nmodels run in the browser"); d.box(0, 17, 22, 9, "Private workspace\n(web pages)")
    d.box(34, 17, 22, 9, "API (FastAPI)\nchecks, reads, writes", 1); d.box(68, 32, 32, 9, "Database\nruns, events, members, analyses"); d.box(68, 17, 32, 9, "File storage\nmodels, signals, reports (checksummed)")
    d.box(34, 1.5, 22, 9, "Dispatcher and queue\nhands jobs to a worker"); d.box(68, 1.5, 32, 9, "Worker\ntrains, runs batches, builds reports", 1); d.box(34, 32, 22, 9, "Bundled pilot files\nweights and results")
    d.arrow((34, 36.5), (22, 36.5)); d.arrow((22, 21.5), (34, 21.5), style="<|-|>"); d.arrow((56, 23.5), (62, 23.5), (62, 36.5), (68, 36.5)); d.arrow((56, 21.5), (68, 21.5), style="<|-|>")
    d.arrow((45, 17), (45, 10.5)); d.arrow((56, 6), (68, 6)); d.arrow((84, 10.5), (84, 17)); d.note(28, 23.4, "HTTPS"); d.note(47, 13.8, "jobs", ha="left"); save(d.fig, "architecture")

    d = Diagram(22)
    for x, text, hot in ((0, "queued", 0), (30, "running", 1), (62, "succeeded", 0)): d.box(x, 12, 16, 7, text, hot)
    d.box(30, 1, 16, 6, "cancelling"); d.box(0, 1, 16, 6, "cancelled"); d.box(62, 1, 16, 6, "failed")
    d.arrow((16, 15.5), (30, 15.5)); d.arrow((46, 15.5), (62, 15.5)); d.arrow((38, 12), (38, 7)); d.arrow((30, 4), (16, 4)); d.arrow((8, 12), (8, 7)); d.arrow((46, 13), (62, 5.5))
    d.note(23, 17, "a worker claims it"); d.note(54, 17, "results saved"); d.note(39, 9.5, "cancel", ha="left"); d.note(23, 5.4, "worker stops"); d.note(9, 9.5, "cancel", ha="left"); d.note(57, 10.6, "error", ha="left")
    d.ax.add_patch(FancyArrowPatch((36, 19), (10, 19), connectionstyle="arc3,rad=.18", arrowstyle="-|>", mutation_scale=8, lw=.9, color=INK, ls="--")); d.note(83, 17.6, "Dashed: worker lost,", ha="left"); d.note(83, 15.4, "one automatic retry", ha="left"); save(d.fig, "job-states")


def worked_example(models):
    """Run the real detector on the first confirmation seed and record what it does with chosen windows."""
    plan = json.loads(Path("configs/v9-pattern-confirmation.json").read_text()); signals, entry = plan["signals"], plan["seeds"][0]
    known, known_rows = draw(entry["signal_seed"], "calibration", signals["calibration_sources"], signals, rd.CLASSES)
    test, rows = draw(entry["signal_seed"], "test", signals["test_sources"], signals, (*rd.CLASSES, "64QAM", "4PAM", "8PSK"))
    pair = [SavedModel(models/entry["model_run"]/name) for name in ("current", "symbol")]
    chances = [sum(model.score(w, "softmax")[1] for model in pair)/2 for w in (known, test)]
    types = [c.argmax(1) for c in chances]
    levels = [noise_cutoff.estimate_snr(w, rd.SNRS[0], rd.SNRS[-1]) for w in (known, test)]
    echoes = [pf.echo_strength(w) for w in (known, test)]
    keep = np.array([row["snr"] >= 6 for row in rows])  # Only clean windows are shown, so the rest need no pattern fit.
    fits = pf.pattern_misfits(known)[np.arange(len(known)), types[0]]
    test, rows = test[keep], [row for row, kept in zip(rows, keep) if kept]
    chance, kind, level, echo = chances[1][keep], types[1][keep], levels[1][keep], echoes[1][keep]
    fit = pf.pattern_misfits(test)[np.arange(len(test)), kind]
    detector = pf.PatternDetector(fits, levels[0], echoes[0], types[0], known_rows, plan["nominal_fpr"])
    ranks, flagged = detector.flag(fit, level, echo, kind)
    cuts = noise_cutoff.cutoffs(detector.policy, level)
    def record(i):
        name = rd.CLASSES[kind[i]]; filtered = pf.matched(test[i:i+1])
        return {"true": rows[i]["label"], "channel": rows[i]["channel"], "nominal_snr": rows[i]["snr"], "estimated_snr": float(level[i]), "echo": float(echo[i]),
                "probabilities": chance[i].round(4).tolist(), "named": name, "misfit_plain": float(pf.misfit(pf.plain_symbols(filtered), name)[0]),
                "misfit_corrected": float(pf.misfit(pf.corrected_symbols(filtered), name)[0]), "rank": float(ranks[i]), "cutoff": float(cuts[i]), "flagged": bool(flagged[i])}
    first = lambda label, channel, extra=lambda i: True: next(i for i, row in enumerate(rows) if row["label"] == label and row["channel"] == channel and row["snr"] == 18 and extra(i))
    chosen = [first("16QAM", "rician"), first("64QAM", "rician"), first("8PSK", "rician"), first("4PAM", "rayleigh", lambda i: rd.CLASSES[kind[i]] == "16QAM" and not flagged[i])]
    (OUT.parent/"worked-example.json").write_text(json.dumps([record(i) for i in chosen], indent=1)+"\n", encoding="utf-8")

    labels = np.array([row["label"] for row in rows]); named = kind == 2
    a, b = fit[named & (labels == "16QAM")], fit[named & (labels == "64QAM")]
    clean = np.array([row["snr"] >= 6 for row in known_rows]) & (types[0] == 2) & np.array([row["label"] == "16QAM" for row in known_rows])
    cut = float(np.quantile(fits[clean], .9, method="higher"))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), width_ratios=(1.75, 1)); bins = np.linspace(0, .14, 57)
    axes[0].hist(a, bins, weights=np.full(len(a), 100/len(a)), color=BLUE, alpha=.75, label="16QAM (known)"); axes[0].hist(b, bins, weights=np.full(len(b), 100/len(b)), color=ORANGE, alpha=.65, label="64QAM (unknown)")
    axes[0].axvline(cut, color=INK, lw=1.1); top = axes[0].get_ylim()[1]; axes[0].text(cut+.0015, top*.97, "cutoff", va="top", fontsize=8.6)
    axes[0].set(xlabel="Misfit score (higher = stranger)", ylabel="Share of signals (%)", title="Two groups of scores and one cutoff"); axes[0].legend(loc="upper right", bbox_to_anchor=(1.03, 1))
    points = np.sort(np.concatenate((a, b, [np.inf, -np.inf])))[::-1]; fpr, tpr = (np.array([(v > p).mean() for p in points]) for v in (a, b))
    area = float((a[:, None] < b).mean()+.5*(a[:, None] == b).mean())
    axes[1].plot(100*fpr, 100*tpr, color=BLUE, lw=1.7); axes[1].plot([0, 100], [0, 100], color=MUTED, lw=.8, ls=(0, (4, 3))); axes[1].scatter([100*(a > cut).mean()], [100*(b > cut).mean()], s=34, color=INK, zorder=4)
    axes[1].annotate("this cutoff", (100*(a > cut).mean(), 100*(b > cut).mean()), xytext=(9, -11), textcoords="offset points", fontsize=8.4)
    axes[1].text(97, 6, f"area (AUROC) = {area:.2f}", ha="right", fontsize=8.6); axes[1].set(xlabel="False alarms (%)", ylabel="Unknowns caught (%)", title="Every possible cutoff", xlim=(0, 100), ylim=(0, 101), aspect="equal", xticks=(0, 50, 100), yticks=(0, 50, 100))
    fig.tight_layout(pad=.4, w_pad=1.2); save(fig, "cutoff")
    print(json.dumps({"cut": cut, "false_alarm": float((a > cut).mean()), "caught": float((b > cut).mean()), "auroc": area, "known": len(a), "unknown": len(b),
                      "detector_false_alarm": float(flagged[named & (labels == "16QAM")].mean()), "detector_caught": float(flagged[named & (labels == "64QAM")].mean())}))


if __name__ == "__main__":
    for step in (signal_views, constellations, noise_and_echo, correction, results, diagrams): step()
    if len(sys.argv) > 1: worked_example(Path(sys.argv[1]))
