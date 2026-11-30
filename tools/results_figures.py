"""Two-panel source-spectrum figures for the LaTeX paper's Results section (7x6.5 in, paper style).

Run from fibre_analysis/:
    uv run python tools/results_figures.py

Writes ../report/figures/ (not ../figures/, which REPORT.md refers to):
    fig03_fp_scan_spectrum.png   (a) FP contrast scan with comb fit, (b) reconstructed spectrum + data sheet
    fig01_setup_A_amp.png   amplifier diagram with the paper's naming (amplifier 1 in arm 1, amplifier 2 in arm 2)
    fig10_one_amp_contrast.png   (a) FP and (b) SLD contrast against amplifier current with the limit, stacked
    fig14_two_amp_contrast.png   contrast with an amplifier in each arm, one-amplifier result for comparison
    fig06_gain_vs_input.png   net gain against input (plain-arm signal) at 80, 100 and 120 mA, six FP powers
    fig15_vibrometer_example.png   example capture; right axis labelled as the speaker voltage (channel B)
    fig05_sld_envelope_spectrum.png   (a) SLD contrast envelope with fit, (b) reconstructed spectrum + data sheet
Same data and analysis as tools/section3_figures.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_style import minor, paper_style
from section3_figures import _scan, label
from section6_figures import fig_drive, fig_example, fig_fading, summary_rows

from fibre_analysis import setup_a
from fibre_analysis.envelope import analyse_fp, analyse_sld
from fibre_analysis.spectrum import datasheet_spectrum, reconstruct

OUT = Path(__file__).resolve().parents[2] / "report" / "figures"
DATA = Path(__file__).resolve().parents[1] / "data"
SIZE = (7, 6.5)


def _spectrum_panel(ax, x, c, source: str, cond: str, half_window_nm: float, legend_loc: str) -> None:
    centre = setup_a.SLD_CENTRE_NM if source == "sld" else setup_a.FP_CENTRE_NM
    sp = reconstruct(x, c, centre, None, "hann")
    view = np.abs(sp.wavelength_nm - centre) <= min(half_window_nm, sp.range_nm)
    wl = sp.wavelength_nm[view]
    ax.plot(wl, sp.intensity[view], color="C0", label="reconstructed from scan")
    ax.plot(wl, datasheet_spectrum(source, wl), "--", color="C1", lw=1.2, label=f"data sheet ({cond})")
    ax.set_xlabel(f"Wavelength (nm), centred on an assumed {centre:g} nm")
    ax.set_ylabel("Intensity (normalised)")
    ax.set_xlim(wl.min(), wl.max())
    ax.set_ylim(0, 1.08)
    ax.legend(loc=legend_loc, fontsize=10)


def fp_figure() -> None:
    _, x, c, err = _scan("fp_scan_main.csv")
    lam = setup_a.FP_CENTRE_NM
    res = analyse_fp(x, c, lam, 0.6 * setup_a.fp_round_trip_um())
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=SIZE)
    for k, xp in enumerate(res.peaks_um):
        ax1.axvline(xp / 1e3, color="C1", lw=0.8, ls="--", label="contrast peaks (comb fit)" if k == 0 else None)
    ax1.errorbar(x / 1e3, c, yerr=err, fmt="o", ms=3, color="C0", label="measured")
    ax1.set_xlabel("Main micrometer (mm)")
    ax1.set_ylabel("Fringe contrast")
    ax1.set_xlim(0, 25)
    ax1.set_ylim(0, 1.18)
    ax1.legend(loc="upper center", fontsize=10, ncol=2)
    _spectrum_panel(ax2, x, c, "fp", "24.1 mA, 25 °C", 6.0, "upper left")
    label(ax1, "(a)", y=0.97)
    label(ax2, "(b)", x=0.97, ha="right")
    for ax in (ax1, ax2):
        minor(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig03_fp_scan_spectrum.png")
    plt.close(fig)
    print(f"fp: {len(res.peaks_um)} revivals, 2nL = {res.spacing_um:.0f} um")


def sld_figure() -> None:
    _, x, c, err = _scan("sld_scan_main.csv")
    lam = setup_a.SLD_CENTRE_NM
    res = analyse_sld(x, c, err, lam, 0.0)
    xx = np.linspace(x.min(), x.max(), 1000)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=SIZE)
    ax1.errorbar(x / 1e3, c, yerr=err, fmt="o", ms=3, color="C0", label="measured")
    ax1.plot(xx / 1e3, res.model(xx), color="C1", label=f"fit: $\\Delta\\lambda$ = {res.bandwidth_nm:.1f} nm")
    ax1.set_xlabel("Main micrometer (mm)")
    ax1.set_ylabel("Fringe contrast")
    ax1.set_xlim(x.min() / 1e3, x.max() / 1e3)
    ax1.set_ylim(min(-0.02 * np.nanmax(c), ax1.get_ylim()[0]), 1.4 * np.nanmax(c))
    ax1.legend(loc="upper left", fontsize=10)
    _spectrum_panel(ax2, x, c, "sld", "650 mA", 2.5 * setup_a.SLD_FWHM_NM, "upper right")
    label(ax1, "(a)", x=0.97, ha="right")
    label(ax2, "(b)", x=0.03, ha="left")
    for ax in (ax1, ax2):
        minor(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig05_sld_envelope_spectrum.png")
    plt.close(fig)
    print(f"sld: peak {np.nanmax(c):.3f}, FWHM {res.bandwidth_nm:.1f} nm")


def apparatus_figure() -> None:
    """Amplifier diagram with the paper's naming: amplifier 1 in arm 1, amplifier 2 in arm 2.

    tools/apparatus_figures.py (and REPORT.md, the data files) call the arm-2 amplifier 'amplifier 1' and the
    arm-1 amplifier 'amplifier 2'. Here the two names are swapped and the figure is written to report/figures/.
    """
    import apparatus_figures as af

    swap = {"amp1": "amp2", "amp2": "amp1"}
    af.CONFIGS = [
        (a, b, [swap.get(c, c) for c in arm1], [swap.get(c, c) for c in arm2]) for a, b, arm1, arm2 in af.CONFIGS
    ]
    af.FIG_DIR = OUT
    af.style()
    af.save(af.setup_a_amp_pair(), "fig01_setup_A_amp")


def _trace_mean(path: Path) -> float:
    vals = []
    for line in open(path).read().splitlines()[3:]:
        try:
            vals.append(float(line.split(",")[1]))
        except (IndexError, ValueError):
            pass
    return sum(vals) / len(vals)


def _by_current(path: Path, col: str) -> dict[float, list[float]]:
    import csv
    from collections import defaultdict

    d = defaultdict(list)
    for r in csv.DictReader(open(path)):
        d[float(r["x"])].append(float(r[col]))
    return d


def _limit(i1: float, ase: float, i2: float) -> float:
    return 2 * np.sqrt(max(i1 - ase, 0.0) * i2) / (i1 + i2)


def contrast_figure() -> None:
    """One amplifier: contrast against amplifier current with the limit of Eq. (cmax), FP above SLD.

    Limit = 2 sqrt(I1_sig I2)/(I1 + I2): I1 = amplified arm alone, I1_sig = I1 - laser-off ASE (interpolated
    in current), I2 = plain arm alone (REPORT.md 4.3, 8.5).
    """
    ase = {k: float(np.mean(v)) for k, v in _by_current(DATA / "amp1_ase_main.csv", "mean").items()}
    ak = sorted(ase)
    ase_at = lambda i: float(np.interp(i, ak, [ase[k] for k in ak]))  # noqa: E731

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=SIZE)
    # (a) FP, balance scan on the revival
    i2 = _trace_mean(DATA / "amp1_fp_plainarm_1p31mW_main.csv")
    amp = _by_current(DATA / "amp1_fp_amparm_balance_main.csv", "mean")
    c = _by_current(DATA / "amp1_fp_both_balance_rev_main.csv", "contrast")
    cur = sorted(c)
    ax1.plot(
        cur, [_limit(float(np.mean(amp[i])), ase_at(i), i2) for i in cur], "k--", lw=1.2, label="Theoretical limit"
    )
    ax1.errorbar(
        cur,
        [np.mean(c[i]) for i in cur],
        yerr=[np.std(c[i], ddof=1) / np.sqrt(len(c[i])) for i in cur],
        fmt="o",
        color="C0",
        ms=6,
        label="Mean of 10, on contrast peak",
    )
    ax1.set_xlim(27, 83)
    label(ax1, "(a) FP laser, 1.31 mW")
    # (b) SLD at its zero
    i2 = _trace_mean(DATA / "amp1_sld_plainarm_main.csv")
    amp = _by_current(DATA / "amp1_sld_amparm_main.csv", "mean")
    c = _by_current(DATA / "amp1_sld_both_main.csv", "contrast")
    cur = [i for i in sorted(c) if i in amp]
    ax2.plot(
        cur, [_limit(float(np.mean(amp[i])), ase_at(i), i2) for i in cur], "k--", lw=1.2, label="Theoretical limit"
    )
    ax2.errorbar(
        cur,
        [np.mean(c[i]) for i in cur],
        yerr=[np.std(c[i], ddof=1) / np.sqrt(len(c[i])) for i in cur],
        fmt="^",
        color="C2",
        ms=6,
        label="Mean of 3, at SLD zero",
    )
    ax2.set_xlim(-3, 103)
    label(ax2, "(b) SLD, 172.7 mA")
    for ax in (ax1, ax2):
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Fringe contrast")
        ax.set_xlabel("Amplifier current (mA)")
        ax.legend(loc="upper right", fontsize=10)
        minor(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig10_one_amp_contrast.png")
    plt.close(fig)


def two_amp_figure() -> None:
    """Amplifier in each arm (FP 1.31 mW, arms matched): contrast against amplifier 1 current.

    Same data as tools/section5_figures.py.
    """
    import statistics as st

    from section5_figures import PAIRS, S4_LIMIT, groups

    both = groups("amp2_fp_both_main")
    ase = groups("amp2_ase_fp_pairs_main")
    x, mean, sem, top, lim = [], [], [], [], []
    for i1, _i2, _arm in PAIRS:
        c = [float(r["contrast"]) for r in both[i1]]
        tot = st.mean(float(r["mean"]) for r in both[i1])
        n = st.mean(float(r["mean"]) for r in ase[i1])
        x.append(i1)
        mean.append(st.mean(c))
        sem.append(st.stdev(c) / len(c) ** 0.5)
        top.append(max(c))
        lim.append(1 - n / tot)
    one = groups("amp1_fp_both_balance_rev_main")
    x1 = sorted(one)
    c1 = [st.mean(float(r["contrast"]) for r in one[k]) for k in x1]
    e1 = [st.stdev([float(r["contrast"]) for r in one[k]]) / len(one[k]) ** 0.5 for k in x1]

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(x, lim, "-", color="C0", label="Two amplifiers, limit")
    ax.plot(sorted(S4_LIMIT), [S4_LIMIT[k] for k in sorted(S4_LIMIT)], "--", color="C1", label="One amplifier, limit")
    ax.errorbar(x, mean, yerr=sem, fmt="o", color="C0", label="Two amplifiers, mean of 10")
    ax.plot(x, top, "^", mfc="none", color="C0", label="Two amplifiers, highest capture")
    ax.errorbar(x1, c1, yerr=e1, fmt="s", color="C1", label="One amplifier, mean of 10")
    ax.set_xlabel("Amplifier 2 current (mA)")
    ax.set_ylabel("Fringe contrast")
    ax.set_ylim(0, 0.9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=9, ncol=2, frameon=True)
    minor(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig14_two_amp_contrast.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _mean_by_current(path: Path) -> dict[float, float]:
    import csv
    from collections import defaultdict

    d = defaultdict(list)
    for r in csv.DictReader(open(path)):
        d[float(r["x"])].append(float(r["mean"]))
    return {k: sum(v) / len(v) for k, v in d.items()}


def gain_figure() -> None:
    """Net gain = (amplified arm - laser-off ASE) / input, as REPORT.md 4.5/8.6-8.7.

    Input = the settled plain arm (mV, REPORT.md 4.5 table) scaled by arm 2 / plain arm = 0.418 V / 0.0353 V.
    """
    k = 0.418 / 0.0353
    # (plain-arm input in V, 1 sd in V, gain-run file)
    runs = [
        (0.0021, 0.0004, "amp1_gain_fp_0p2mW_main.csv"),
        (0.0081, 0.0007, "amp1_gain_fp_0p5mW_main.csv"),  # 0.5 mW input interpolated in REPORT.md
        (0.0105, 0.0007, "amp1_gain_fp_0p8mW_main.csv"),
        (0.0178, 0.0006, "amp1_gain_fp_1p1mW_main.csv"),
        (0.0246, 0.0005, "amp1_gain_fp_1p4mW_main.csv"),
        (0.0351, 0.0001, "amp1_gain_fp_1p8mW_rev_main.csv"),
    ]
    ase = _mean_by_current(DATA / "amp1_gain_ase_main.csv")
    fig, ax = plt.subplots()
    for cur, fmt, col in ((120, "o", "C0"), (100, "s", "C1"), (80, "^", "C2")):
        xs, ys, xe = [], [], []
        for plain, sd, f in runs:
            g = _mean_by_current(DATA / f)
            sig = g[cur] - g[0] - ase[cur]
            xs.append(plain * 1e3)
            xe.append(sd * 1e3)
            ys.append(10 * np.log10(sig / (k * plain)))
        ax.errorbar(xs, ys, xerr=xe, fmt=fmt + "-", color=col, ms=6, lw=1, label=f"{cur} mA")
        print(f"gain {cur} mA:", " ".join(f"{y:.1f}" for y in ys))
    ax.set_xscale("log")
    ax.set_xlabel("Input: plain-arm signal (mV)")
    ax.set_ylabel("Net gain (dB)")
    ax.set_xlim(1.5, 50)
    ax.set_xticks([2, 5, 10, 20, 40])
    ax.set_xticklabels(["2", "5", "10", "20", "40"])
    ax.legend(loc="upper right", title="Amplifier current", fontsize=10, title_fontsize=10)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.tight_layout()
    fig.savefig(OUT / "fig06_gain_vs_input.png")
    plt.close(fig)


def vibrometer_figures() -> None:
    # shading starts between 5 V (counting still agrees) and 6 V (first clear failure, ~10% low)
    fig_drive(summary_rows(), OUT, 5.5, "fringe counting\nfails", "windowed FT fit")
    fig_fading(OUT, stacked=True)
    # paper copy of the example capture: right axis is channel B, the voltage across the speaker
    fig_example(OUT, drive_label="Speaker voltage (V)", trim_x=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    apparatus_figure()
    paper_style()
    fp_figure()
    sld_figure()
    contrast_figure()
    two_amp_figure()
    gain_figure()
    vibrometer_figures()


if __name__ == "__main__":
    main()
