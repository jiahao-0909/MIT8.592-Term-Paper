"""Figures, re-plotted ONLY from saved results (no recomputation of the model).

`python -m allele_memory plot --figure all` reads configs/figures.toml, which names
the run directories used by each figure, and writes PDF (embedded TrueType fonts),
editable SVG (text kept as text) and 600-dpi PNG previews, plus a JSON manifest per
figure with input file hashes, software versions and the command used.

Analytic curves (Fig. 1b dwell densities, slow/fast reference lines) are closed-form
evaluations and are labelled as such in the manifests.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

from .runio import PROJECT_ROOT, environment_info, load_toml, sha256_file  # noqa: E402

MM = 1 / 25.4
COL_W = 86 * MM          # single column (REVTeX reprint \columnwidth = 246 pt = 86.4 mm)
PAGE_W = 178 * MM        # double column
C_EXP, C_ERL = "#0072B2", "#D55E00"      # model identity (validated, Okabe-Ito)
C_PLUS, C_MINUS = "#009E73", "#CC79A7"   # environmental sign (always with text labels)
C_REF = "#555555"
TEXT = "#191919"


def apply_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "lines.linewidth": 1.2, "lines.markersize": 3.5,
        "legend.frameon": False, "legend.handlelength": 2.2,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 600, "figure.dpi": 150,
        "axes.edgecolor": TEXT, "text.color": TEXT, "axes.labelcolor": TEXT,
        "xtick.color": TEXT, "ytick.color": TEXT,
    })


def panel_label(ax, s, x=-0.16, y=1.0):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="top", ha="left")


# ----------------------------------------------------------------------------- data access
def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fcol(rows, key):
    return np.array([float(r[key]) for r in rows])


class Inputs:
    """Tracks every data file a figure reads (for the manifest)."""

    def __init__(self, runs: dict):
        self.runs = {k: PROJECT_ROOT / v for k, v in runs.items()}
        self.used = {}
        for k, d in self.runs.items():
            if not (d / "COMPLETE.json").exists():
                raise RuntimeError(f"{d} has no COMPLETE.json: refusing to plot an unfinished run")

    def csv(self, run, name):
        p = self.runs[run] / name
        self.used[str(p.relative_to(PROJECT_ROOT))] = sha256_file(p)
        return read_csv(p)

    def npz(self, run, name):
        p = self.runs[run] / name
        self.used[str(p.relative_to(PROJECT_ROOT))] = sha256_file(p)
        return np.load(p)


def save(fig, stem: str, outdir: Path, inputs: Inputs | None, meta: dict):
    outdir.mkdir(parents=True, exist_ok=True)
    files = {}
    for ext in ("pdf", "svg", "png"):
        p = outdir / f"{stem}.{ext}"
        fig.savefig(p, format=ext, dpi=600 if ext == "png" else None,
                    metadata={"Creator": "allele_memory plotting.py"} if ext == "pdf" else None)
        files[ext] = str(p.relative_to(PROJECT_ROOT))
    w, h = fig.get_size_inches()
    manifest = {
        "figure": stem, "outputs": files,
        "size_mm": [round(w * 25.4, 1), round(h * 25.4, 1)],
        "inputs_sha256": inputs.used if inputs else {},
        "runs": {k: str(v.relative_to(PROJECT_ROOT)) for k, v in inputs.runs.items()} if inputs else {},
        "command": "python -m allele_memory " + " ".join(sys.argv[1:]),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "software": {k: v for k, v in environment_info().items() if k in
                     ("python", "numpy", "scipy", "matplotlib", "src_sha256", "hostname")},
        **meta,
    }
    (outdir / f"{stem}.manifest.json").write_text(json.dumps(manifest, indent=2))
    plt.close(fig)
    print(f"  wrote {outdir.relative_to(PROJECT_ROOT)}/{stem}.{{pdf,svg,png}} "
          f"({manifest['size_mm'][0]} x {manifest['size_mm'][1]} mm)")


def tau_edges(tau):
    """Cell edges for a log-spaced, sorted tau grid (geometric midpoints)."""
    lt = np.log10(tau)
    mid = 0.5 * (lt[1:] + lt[:-1])
    edges = np.concatenate([[lt[0] - (mid[0] - lt[0])], mid, [lt[-1] + (lt[-1] - mid[-1])]])
    return 10 ** edges


# ----------------------------------------------------------------------------- Fig. 1
def _node(ax, x, y, text, r=0.32, fc="white", ec=TEXT, square=False, hatch=None, fs=7):
    if square:
        p = FancyBboxPatch((x - r, y - r), 2 * r, 2 * r, boxstyle="round,pad=0,rounding_size=0.06",
                           fc=fc, ec=ec, lw=0.8, hatch=hatch)
    else:
        p = Circle((x, y), r, fc=fc, ec=ec, lw=0.8, hatch=hatch)
    ax.add_patch(p)
    box = dict(boxstyle="round,pad=0.12", fc=fc, ec="none") if hatch else None
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=5, bbox=box)


def _arrow(ax, p0, p1, rad=0.0, color=TEXT, lw=0.8, shrink=10):
    ax.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                 mutation_scale=6, lw=lw, color=color, shrinkA=shrink, shrinkB=shrink))


def fig1(outdir: Path):
    apply_style()
    plt.rcParams["hatch.linewidth"] = 0.5
    fig = plt.figure(figsize=(COL_W, 77 * MM))
    axa = fig.add_axes([0.0, 0.455, 1.0, 0.545])
    axb = fig.add_axes([0.17, 0.12, 0.79, 0.255])
    axa.set_xlim(-0.6, 10.6)
    axa.set_ylim(-3.55, 1.85)
    axa.set_aspect("equal")
    axa.axis("off")
    # Moran chain
    y0 = 0.55
    xs = {"0": 0.0, "1": 1.25, "i-1": 3.55, "i": 5.0, "i+1": 6.45, "N-1": 8.75, "N": 10.0}
    labels = {"0": "$0$", "1": "$1$", "i-1": "$i\\!-\\!1$", "i": "$i$", "i+1": "$i\\!+\\!1$",
              "N-1": "$N\\!-\\!1$", "N": "$N$"}
    for k, x in xs.items():
        _node(axa, x, y0, labels[k], r=0.4 if k in ("i-1", "i+1", "N-1") else 0.34,
              square=k in ("0", "N"), fc="#eeeeee" if k in ("0", "N") else "white", fs=6.5)
    for xa, xb in ((1.25, 3.55), (6.45, 8.75)):
        axa.text(0.5 * (xa + xb), y0, "$\\cdots$", ha="center", va="center", fontsize=8)
    _arrow(axa, (5.0, y0), (6.45, y0), rad=-0.55)
    _arrow(axa, (5.0, y0), (3.55, y0), rad=-0.55)
    axa.text(5.72, y0 + 0.52, "$b_E(i)$", ha="center", va="bottom", fontsize=7)
    axa.text(4.28, y0 - 0.52, "$d_E(i)$", ha="center", va="top", fontsize=7)
    _arrow(axa, (1.25, y0), (0.0, y0), rad=-0.55, color=C_REF, lw=0.6)
    _arrow(axa, (8.75, y0), (10.0, y0), rad=-0.55, color=C_REF, lw=0.6)
    axa.text(0.0, y0 + 0.5, "extinct", ha="center", va="bottom", fontsize=6.5, color=C_REF)
    axa.text(10.0, y0 + 0.5, "fixed", ha="center", va="bottom", fontsize=6.5, color=C_REF)
    axa.text(1.25, y0 + 0.48, "start", ha="center", va="bottom", fontsize=6.5, color=C_REF)
    axa.text(5.0, 1.85, "Moran mutant count $i$ (absorbing at $0$ and $N$)",
             ha="center", va="top", fontsize=7)
    # environments
    ye = -2.0
    axa.text(1.55, -0.72, "exponential ($m=2$)", ha="center", va="center", fontsize=7)
    axa.text(7.3, -0.72, "Erlang-2 ($m=4$)", ha="center", va="center", fontsize=7)
    tint_p, tint_m = "#c8ecdf", "#f2d9e8"
    _node(axa, 0.65, ye, "$+$", r=0.42, fc=tint_p, ec=C_PLUS)
    _node(axa, 2.45, ye, "$-$", r=0.42, fc=tint_m, ec=C_MINUS, hatch="//////")
    _arrow(axa, (0.65, ye), (2.45, ye), rad=-0.5)
    _arrow(axa, (2.45, ye), (0.65, ye), rad=-0.5)
    axa.text(1.55, ye + 0.78, "$\\nu$", ha="center", va="bottom", fontsize=7)
    axa.text(1.55, ye - 0.78, "$\\nu$", ha="center", va="top", fontsize=7)
    # Erlang 4-cycle: +1 (top-left) -> +2 (top-right) -> -1 (bottom-right) -> -2 (bottom-left)
    cx, cy, dx, dy = 7.3, ye, 1.05, 0.68
    pos = {"+1": (cx - dx, cy + dy), "+2": (cx + dx, cy + dy), "-1": (cx + dx, cy - dy), "-2": (cx - dx, cy - dy)}
    for lab, (x, y) in pos.items():
        plus = lab.startswith("+")
        _node(axa, x, y, f"${lab[0]}_{lab[1]}$", r=0.42, fc=tint_p if plus else tint_m,
              ec=C_PLUS if plus else C_MINUS, hatch=None if plus else "//////")
    order = ["+1", "+2", "-1", "-2"]
    for a, b in zip(order, order[1:] + order[:1]):
        _arrow(axa, pos[a], pos[b], rad=0.0)
    axa.text(cx, cy, "each\n$2\\nu$", ha="center", va="center", fontsize=6.5, linespacing=1.1)
    axa.text(4.45, ye + 0.42, "sign $+$: $r=e^{s_+}$", ha="center", va="center", fontsize=6.5, color=TEXT)
    axa.text(4.45, ye - 0.42, "sign $-$: $r=e^{s_-}$", ha="center", va="center", fontsize=6.5, color=TEXT)
    axa.text(5.0, -3.35, "same mean episode $1/\\nu$ and occupancy $1/2$ per sign",
             ha="center", va="center", fontsize=6.5, color=C_REF)
    axa.text(0.005, 0.995, "(a)", transform=axa.transAxes, fontsize=9, fontweight="bold", va="top")
    # (b) analytic dwell densities
    z = np.linspace(0, 5, 501)
    axb.plot(z, np.exp(-z), color=C_EXP, ls="-", label="exponential, CV$^2=1$")
    axb.plot(z, 4 * z * np.exp(-2 * z), color=C_ERL, ls="--", label="Erlang-2, CV$^2=1/2$")
    axb.axvline(1.0, color=C_REF, lw=0.6, ls=":")
    axb.text(1.06, 0.93, "mean", fontsize=6.5, color=C_REF, va="top")
    axb.set_xlim(0, 5)
    axb.set_ylim(0, 1.05)
    axb.set_xlabel("scaled sign-episode duration $z=\\nu D$")
    axb.set_ylabel("density (analytic)")
    axb.legend(loc="upper right", handlelength=2.4)
    panel_label(axb, "b", x=-0.205, y=1.12)
    save(fig, "fig1_model", outdir, None,
         {"content": {"a": "schematic (no data)", "b": "analytic densities exp(-z) and 4 z exp(-2z)"},
          "caption_key": "fig:model"})


# ----------------------------------------------------------------------------- Fig. 2
def _mc_points(inp, run_sel, run_dp, N):
    """Per-model MC estimates at N from the check and Delta-p runs."""
    pts = []
    for run in (run_sel, run_dp):
        for r in inp.csv(run, "mc_models.csv"):
            if int(r["N"]) == N and r["mode"] == "rates":
                pts.append(r)
    return pts


def fig2(inp: Inputs, outdir: Path):
    apply_style()
    rows = [r for r in inp.csv("main_curve", "contrast.csv") if r["grid"] == "grid"]
    rows.sort(key=lambda r: float(r["tau"]))
    tau = fcol(rows, "tau")
    pe, pE, dp = fcol(rows, "p_exp"), fcol(rows, "p_erl2"), fcol(rows, "dp")
    ps, pf = float(rows[0]["p_slow"]), float(rows[0]["p_fast"])
    cross = [r for r in inp.csv("main_curve", "crossings.csv") if r["nu_star"]]
    mc = _mc_points(inp, "mc_selected", "mc_dp", 100)
    mcdp = inp.csv("mc_dp", "mc_dp.csv")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL_W, 88 * MM), sharex=True,
                                   gridspec_kw={"height_ratios": [1.25, 1.0], "hspace": 0.08})
    fig.subplots_adjust(left=0.165, right=0.975, top=0.985, bottom=0.115)
    ax1.axhline(pf, color=C_REF, lw=0.7, ls=(0, (1, 1.5)))
    ax1.axhline(ps, color=C_REF, lw=0.7, ls=(0, (4, 1.5, 1, 1.5)))
    ax1.text(1.4e-3, pf - 0.0018, "$p_{\\rm fast}$", fontsize=7, color=C_REF, va="top")
    ax1.text(7e3, ps - 0.0018, "$p_{\\rm slow}$", fontsize=7, color=C_REF, va="top", ha="right")
    ax1.plot(tau, pe, color=C_EXP, ls="-", label="exponential")
    ax1.plot(tau, pE, color=C_ERL, ls="--", label="Erlang-2")
    for r in mc:
        model = r["model"]
        t = float(r["tau"])
        y, lo, hi = float(r["p_stat_hat"]), float(r["wilson_lo"]), float(r["wilson_hi"])
        ax1.errorbar([t], [y], yerr=[[y - lo], [hi - y]], fmt="o" if model == "exp" else "s",
                     ms=3.2, mfc=C_EXP if model == "exp" else "white",
                     mec=C_EXP if model == "exp" else C_ERL, ecolor=C_EXP if model == "exp" else C_ERL,
                     elinewidth=0.8, capsize=1.5, capthick=0.6, mew=0.8, zorder=6)
    ax1.errorbar([], [], yerr=[], fmt="o", ms=3.2, mfc=C_EXP, mec=C_EXP, ecolor=C_EXP, label="Gillespie, exp.")
    ax1.errorbar([], [], yerr=[], fmt="s", ms=3.2, mfc="white", mec=C_ERL, ecolor=C_ERL, label="Gillespie, Erl.")
    ax1.set_ylabel("fixation probability $p_{\\rm fix}$")
    ax1.set_ylim(0.058, 0.136)
    ax1.legend(loc="center left", bbox_to_anchor=(0.0, 0.58), ncol=1, borderaxespad=0.3,
               labelspacing=0.3)
    panel_label(ax1, "a", x=-0.205)
    # (b) Delta p
    ax2.axhline(0, color=C_REF, lw=0.6)
    ax2.plot(tau, 1e3 * dp, color=TEXT, ls="-", lw=1.2, label="backward equation")
    for r in mcdp:
        t = 1 / float(r["nu"])
        d, se = float(r["dp_hat"]), float(r["se_hat"])
        ax2.errorbar([t], [1e3 * d], yerr=[1e3 * 1.959963984540054 * se], fmt="D", ms=3.2, mfc="white",
                     mec=TEXT, ecolor=TEXT, elinewidth=0.8, capsize=1.5, capthick=0.6, mew=0.8, zorder=6)
    ax2.errorbar([], [], yerr=[], fmt="D", ms=3.2, mfc="white", mec=TEXT, ecolor=TEXT,
                 label="Gillespie (95% CI)")
    for c in cross:
        ts = float(c["tau_star"])
        ax2.annotate(f"$\\tau^*\\!={ts:.2f}$", xy=(ts, 0), xytext=(ts * 0.03, -2.6), fontsize=6.5,
                     arrowprops=dict(arrowstyle="-", lw=0.5, color=C_REF), color=TEXT)
    ax2.set_xscale("log")
    ax2.set_xlim(tau.min(), tau.max())
    ax2.set_ylim(-10.5, 3.2)
    ax2.set_ylabel("$\\Delta p$ ($10^{-3}$)")
    ax2.set_xlabel("mean sign-episode duration $\\tau=1/\\nu$ (generations)")
    ax2.legend(loc="lower left", borderaxespad=0.3)
    panel_label(ax2, "b", x=-0.205)
    save(fig, "fig2_main", outdir, inp,
         {"content": {"a": "backward-equation p_stat (lines), closed-form limits (reference lines), "
                           "Gillespie estimates with Wilson 95% intervals (symbols)",
                      "b": "Delta p = transformation of (a); Gillespie Delta p with normal 95% CI at the "
                           "two pre-registered Delta-p-resolving points"},
          "parameters": "N=100, s_plus=0.3, s_minus=-0.2, stationary introduction",
          "caption_key": "fig:main"})


# ----------------------------------------------------------------------------- Fig. 3
def fig3(inp: Inputs, outdir: Path):
    apply_style()
    rows = [r for r in inp.csv("nsweep", "contrast.csv") if r["grid"] == "grid"]
    Ns = sorted({int(r["N"]) for r in rows})
    taus = np.array(sorted({float(r["tau"]) for r in rows}))
    Z = np.full((len(Ns), len(taus)), np.nan)
    for r in rows:
        Z[Ns.index(int(r["N"])), int(np.argmin(np.abs(taus - float(r["tau"]))))] = float(r["dp"])
    assert np.all(np.isfinite(Z)), "missing grid cells"
    vmax = 10.0  # in units of 1e-3; covers max |Delta p| = 9.73e-3 without clipping
    assert np.nanmax(np.abs(Z)) * 1e3 <= vmax
    cross = [r for r in inp.csv("nsweep", "crossings.csv") if r.get("nu_star")]
    main = [r for r in inp.csv("main_curve", "contrast.csv") if r["grid"] == "grid"]
    main.sort(key=lambda r: float(r["tau"]))
    cells = inp.csv("mc_selected", "mc_cells.csv") + inp.csv("mc_dp", "mc_cells.csv")

    edges_t = tau_edges(taus)
    fig = plt.figure(figsize=(COL_W, 100 * MM))
    ax1 = fig.add_axes([0.165, 0.585, 0.665, 0.395])
    cax = fig.add_axes([0.845, 0.585, 0.025, 0.395])
    # (b) shares the per-decade scale and left edge of (a), so decades line up vertically;
    # it extends to the end of the main curve (tau = 1e4) to show its full sampled range.
    t_end = max(float(r["tau"]) for r in main)
    w_b = 0.665 * math.log10(t_end / edges_t[0]) / math.log10(edges_t[-1] / edges_t[0])
    ax2 = fig.add_axes([0.165, 0.09, w_b, 0.385])
    edges_n = np.arange(len(Ns) + 1) - 0.5
    mesh = ax1.pcolormesh(edges_t, edges_n, 1e3 * Z, cmap="BrBG", vmin=-vmax, vmax=vmax,
                          shading="flat", edgecolors="face", linewidth=0, rasterized=False)
    for c in cross:
        ax1.plot(float(c["tau_star"]), Ns.index(int(c["N"])), marker="o", ms=3.0, mfc="white",
                 mec=TEXT, mew=0.8, ls="none", zorder=5)
    ax1.plot([], [], marker="o", ms=3.0, mfc="white", mec=TEXT, mew=0.8, ls="none",
             label="sign change $\\tau^*(N)$")
    ax1.set_xscale("log")
    ax1.set_xlim(edges_t[0], edges_t[-1])
    ax1.set_yticks(range(len(Ns)))
    ax1.set_yticklabels([str(n) for n in Ns])
    ax1.tick_params(axis="y", which="minor", left=False, right=False)
    ax1.set_ylabel("population size $N$")
    ax1.set_xlabel("$\\tau=1/\\nu$ (generations)", labelpad=1)
    ax1.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.2, fontsize=6.5)
    cb = fig.colorbar(mesh, cax=cax, ticks=[-10, -5, 0, 5, 10])
    cb.set_label("$\\Delta p$ ($10^{-3}$)", labelpad=2)
    cb.ax.tick_params(labelsize=6.5, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    panel_label(ax1, "a", x=-0.235, y=1.01)
    # (b) fresh minus stationary (Erlang-2), N = 100
    t = fcol(main, "tau")
    tot = fcol(main, "erl2_fresh_minus_stat")
    cp, cm = fcol(main, "erl2_comp_plus"), fcol(main, "erl2_comp_minus")
    ax2.axhline(0, color=C_EXP, lw=1.0, ls="-", label="exponential ($\\equiv 0$)")
    ax2.plot(t, 1e3 * cp, color=C_PLUS, ls="--", lw=1.0, label="$(u_{+_1}-u_{+_2})/4$")
    ax2.plot(t, 1e3 * cm, color=C_MINUS, ls=(0, (4, 1.5, 1, 1.5)), lw=1.0,
             label="$(u_{-_1}-u_{-_2})/4$")
    ax2.plot(t, 1e3 * tot, color=C_ERL, ls="-", lw=1.3, label="Erlang-2 total")
    # Gillespie: (phat_+1 - phat_+2 + phat_-1 - phat_-2)/4 from stratified cells, N = 100
    by = {}
    for r in cells:
        if r["model"] == "erl2" and int(r["N"]) == 100 and r["mode"] == "rates":
            by.setdefault((r["point"], float(r["nu"])), {})[r["phase"]] = r
    for (pid, nu), ph in sorted(by.items(), key=lambda kv: kv[0][1]):
        p = {k: float(v["phat"]) for k, v in ph.items()}
        n = {k: float(v["n"]) for k, v in ph.items()}
        est = 0.25 * (p["+1"] - p["+2"] + p["-1"] - p["-2"])
        se = 0.25 * math.sqrt(sum(p[k] * (1 - p[k]) / n[k] for k in p))
        ax2.errorbar([1 / nu], [1e3 * est], yerr=[1e3 * 1.959963984540054 * se], fmt="s", ms=3.0,
                     mfc="white", mec=C_ERL, ecolor=C_ERL, elinewidth=0.8, capsize=1.5, capthick=0.6,
                     mew=0.8, zorder=6)
    ax2.errorbar([], [], yerr=[], fmt="s", ms=3.0, mfc="white", mec=C_ERL, ecolor=C_ERL,
                 label="Gillespie, Erl. (95% CI)")
    ax2.set_xscale("log")
    ax2.set_xlim(edges_t[0], t_end)
    ax2.set_xlabel("mean sign-episode duration $\\tau=1/\\nu$ (generations)")
    ax2.set_ylabel("$p_{\\rm fresh}-p_{\\rm stat}$ ($10^{-3}$)")
    ax2.legend(loc="upper left", fontsize=6.3, labelspacing=0.25, handlelength=2.4, borderaxespad=0.3)
    fig.text(0.165 - 0.235 * 0.665, 0.09 + 0.385 * 1.02, "(b)", fontsize=9, fontweight="bold",
             va="top", ha="left")
    save(fig, "fig3_robustness", outdir, inp,
         {"content": {"a": "Delta p on the sampled 8 x 31 (N, tau) grid; flat cells, no interpolation; "
                           "symmetric colour scale +-1e-2 covers all values (no clipping); "
                           "markers = brentq zeros of Delta p(nu)",
                      "b": "Erlang-2 fresh (sign weights 1/2, first phase) minus stationary introduction "
                           "at N=100 and its two sign components (sum = total); Gillespie estimates from "
                           "the stratified per-phase counts"},
          "parameters": "s_plus=0.3, s_minus=-0.2; (a) N in {20,...,300}; (b) N=100",
          "caption_key": "fig:robust"})


# ----------------------------------------------------------------------------- diagnostics
def diagnostics(inp: Inputs, outdir: Path):
    apply_style()
    conv = inp.csv("validation", "convergence.csv")
    fig, axs = plt.subplots(1, 3, figsize=(PAGE_W, 58 * MM))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.2, top=0.9, wspace=0.32)
    styles = {30: ":", 100: "-", 300: "--"}
    for regime, ax, title in (("slow", axs[0], "slow end: $|p-p_{\\rm slow}|$"),
                              ("fast", axs[1], "fast end: $|p-p_{\\rm fast}|$")):
        for model, col in (("exp", C_EXP), ("erl2", C_ERL)):
            for N, ls in styles.items():
                rr = sorted([r for r in conv if r["regime"] == regime and r["model"] == model
                             and int(r["N"]) == N], key=lambda r: float(r["nu"]))
                ax.plot(fcol(rr, "nu"), fcol(rr, "abs_dev"), color=col, ls=ls, marker="o", ms=2.2,
                        label=f"{'exp' if model == 'exp' else 'Erl'} N={N}")
        rr = [r for r in conv if r["regime"] == regime and r["model"] in ("exp", "erl2")]
        ax.plot(fcol(rr, "nu"), fcol(rr, "p_bound"), ls="none", marker=".", ms=1.5, color="#999999")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("$\\nu$")
    axs[0].legend(fontsize=5.5, ncol=2)
    axs[0].set_ylabel("deviation from limit (grey: error bound)")
    for N, ls in styles.items():
        for regime in ("slow", "fast"):
            rr = sorted([r for r in conv if r["regime"] == regime and r["model"] == "dp"
                         and int(r["N"]) == N], key=lambda r: float(r["nu"]))
            axs[2].plot(fcol(rr, "nu"), fcol(rr, "abs_dev"), color=TEXT, ls=ls, marker="o", ms=2.2,
                        label=f"N={N}" if regime == "slow" else None)
    x = np.array([1e-6, 1e-4])
    axs[2].plot(x, 3e-1 * x ** 2 / 1e-8 * 1e-8, color=C_REF, lw=0.6)
    axs[2].text(2e-5, 1e-9, "slope 2", fontsize=6, color=C_REF)
    x = np.array([1e2, 1e5])
    axs[2].plot(x, 5e-3 / x, color=C_REF, lw=0.6)
    axs[2].text(3e3, 4e-6, "slope $-1$", fontsize=6, color=C_REF)
    axs[2].set_xscale("log")
    axs[2].set_yscale("log")
    axs[2].set_title("$|\\Delta p|$ at both ends")
    axs[2].set_xlabel("$\\nu$")
    axs[2].legend(fontsize=6)
    save(fig, "diag_convergence", outdir, inp,
         {"content": "validation convergence study (results/validation_*/convergence.csv)"})

    # N-sweep line cuts and alternate selection
    fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 62 * MM))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.2, top=0.9, wspace=0.25)
    rows = [r for r in inp.csv("nsweep", "contrast.csv") if r["grid"] == "grid"]
    Ns = sorted({int(r["N"]) for r in rows})
    cmap = plt.get_cmap("viridis")
    for k, N in enumerate(Ns):
        rr = sorted([r for r in rows if int(r["N"]) == N], key=lambda r: float(r["tau"]))
        axs[0].plot(fcol(rr, "tau"), 1e3 * fcol(rr, "dp"), color=cmap(k / (len(Ns) - 1)), marker="o",
                    ms=1.8, lw=0.9, label=f"N={N}")
    axs[0].axhline(0, color=C_REF, lw=0.5)
    axs[0].set_xscale("log")
    axs[0].set_xlabel("$\\tau=1/\\nu$")
    axs[0].set_ylabel("$\\Delta p$ ($10^{-3}$)")
    axs[0].set_title("N sweep line cuts ($s_\\pm=0.3,-0.2$), all sampled points")
    axs[0].legend(fontsize=5.5, ncol=2)
    alt = [r for r in inp.csv("alt_selection", "contrast.csv") if r["grid"] == "grid"]
    for N, ls in ((30, ":"), (100, "-"), (300, "--")):
        rr = sorted([r for r in alt if int(r["N"]) == N], key=lambda r: float(r["tau"]))
        axs[1].plot(fcol(rr, "tau"), 1e3 * fcol(rr, "dp"), color=TEXT, ls=ls, label=f"N={N}")
    axs[1].axhline(0, color=C_REF, lw=0.5)
    axs[1].set_xscale("log")
    axs[1].set_xlabel("$\\tau=1/\\nu$")
    axs[1].set_title("symmetric $s_\\pm=\\pm0.25$ (not neutral)")
    axs[1].legend(fontsize=6)
    save(fig, "diag_nsweep_alt", outdir, inp, {"content": "N-sweep line cuts and alternate selection"})

    # MC z scores
    fig, ax = plt.subplots(figsize=(COL_W, 55 * MM))
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.2, top=0.95)
    cells = inp.csv("mc_selected", "mc_cells.csv") + inp.csv("mc_dp", "mc_cells.csv")
    z = fcol(cells, "z")
    x = np.arange(len(z))
    col = [C_EXP if r["model"] == "exp" else C_ERL for r in cells]
    ax.scatter(x, z, s=6, c=col, zorder=3)
    for y in (-3.5, 3.5):
        ax.axhline(y, color=C_REF, lw=0.6, ls="--")
    ax.axhline(0, color=C_REF, lw=0.5)
    ax.set_xlabel("phase cell (points in config order)")
    ax.set_ylabel("$z$ (solver variance)")
    ax.set_ylim(-4.2, 4.2)
    save(fig, "diag_mc_z", outdir, inp, {"content": "per-phase z scores of all production Gillespie cells"})

    # fast-end ratio (Erl - fast)/(exp - fast)
    fig, ax = plt.subplots(figsize=(COL_W, 55 * MM))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.2, top=0.95)
    for k, N in enumerate(Ns):
        rr = sorted([r for r in rows if int(r["N"]) == N and float(r["nu"]) >= 10],
                    key=lambda r: float(r["nu"]))
        ratio = fcol(rr, "erl2_minus_fast") / fcol(rr, "exp_minus_fast")
        ax.plot(fcol(rr, "nu"), ratio, color=cmap(k / (len(Ns) - 1)), marker="o", ms=1.8, lw=0.8,
                label=f"N={N}")
    ax.axhline(0.5, color=C_REF, lw=0.6, ls="--")
    ax.set_xscale("log")
    ax.set_ylim(0.3, 0.8)
    ax.set_xlabel("$\\nu$")
    ax.set_ylabel("$(p_{\\rm Erl}-p_{\\rm fast})/(p_{\\rm exp}-p_{\\rm fast})$")
    ax.legend(fontsize=5.5, ncol=2)
    save(fig, "diag_fast_ratio", outdir, inp, {"content": "ratio of fast-end deviations (N sweep)"})


def make_figures(which: str, manifest_path: str):
    cfg = load_toml(PROJECT_ROOT / manifest_path)
    runs = cfg["runs"]
    main_dir = PROJECT_ROOT / "figures" / "main"
    diag_dir = PROJECT_ROOT / "figures" / "diagnostics"
    if which in ("fig1", "all"):
        fig1(main_dir)
    if which in ("fig2", "all"):
        fig2(Inputs({k: runs[k] for k in ("main_curve", "mc_selected", "mc_dp")}), main_dir)
    if which in ("fig3", "all"):
        fig3(Inputs({k: runs[k] for k in ("nsweep", "main_curve", "mc_selected", "mc_dp")}), main_dir)
    if which in ("diagnostics", "all"):
        diagnostics(Inputs({k: runs[k] for k in ("validation", "nsweep", "alt_selection",
                                                 "mc_selected", "mc_dp")}), diag_dir)
