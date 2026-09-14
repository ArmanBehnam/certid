"""Figure for Phase 2: the distribution of |F|.

Reads results/02_frontier_stats.json and writes figures/02_frontier_distribution.{png,pdf}.
Recomputes nothing -- every number drawn here is read from the results file.

Colour: one blue hue plus greys throughout, except panel (d) which carries two
series and uses categorical slots 1-2 (worst adjacent CVD dE 9.1, passes). Static
paper figure, so no hover layer and no dark mode.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

SERIES_1 = "#2a78d6"
SERIES_2 = "#eb6834"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
       "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
       "#184f95", "#104281", "#0d366b"]
BLUE_CMAP = LinearSegmentedColormap.from_list("brandblue", SEQ)


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=MUTED, labelsize=9, length=3, width=1)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(SECONDARY)
    ax.grid(True, axis="y", color=GRID, linewidth=1.0, zorder=0)
    ax.set_axisbelow(True)


def _int_x(ax):
    """|F| and |A| are counts; never draw fractional ticks for them."""
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "02_frontier_stats.json"
    out_stem = sys.argv[2] if len(sys.argv) > 2 else "02_frontier_distribution"
    if not src.exists():
        sys.exit(f"missing {src} -- run run_phase2.py --stage grid first")
    d = json.loads(src.read_text(encoding="utf-8"))
    pooled, cells = d["pooled"], d["cells"]
    cfg = d["config"]

    # Panel (d) needs the |F| >= 2 conditional statistics, which live in the
    # derived file. Unconditional "all same size" is trivially true whenever
    # |F| = 1 and would overstate how blind the cardinality baseline is.
    derived_path = ROOT / "results" / "02_frontier_derived.json"
    derived = (json.loads(derived_path.read_text(encoding="utf-8"))
               if derived_path.exists() else None)
    derived_cells = ({(c["n"], c["p_bi"]): c for c in derived["cells"]}
                     if derived else {})

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    fig.patch.set_facecolor(SURFACE)

    # ---- (a) pooled |F| distribution -----------------------------------
    ax = axes[0][0]
    _style(ax)
    hist = pooled["frontier_hist"]
    xs = [int(k) for k in hist]
    ys = [hist[k] for k in hist]
    total = sum(ys)
    ax.bar(xs, [100 * v / total for v in ys], color=SERIES_1, width=0.72,
           zorder=3, linewidth=0)
    ax.set_xlabel("|F|  (number of frontier elements)", color=SECONDARY, fontsize=10)
    ax.set_ylabel("% of instances", color=SECONDARY, fontsize=10)
    ax.set_title(f"(a)  Pooled distribution of |F|   (N = {pooled['instances']:,})",
                 color=INK, fontsize=11, loc="left", pad=10)
    _int_x(ax)
    med, mean = pooled["frontier_median"], pooled["frontier_mean"]
    f1 = 100 * pooled["frac_frontier_eq_1"]
    ax.annotate(f"median {med:g}   mean {mean:g}\n|F| = 1 in {f1:.1f}% of instances",
                xy=(0.97, 0.93), xycoords="axes fraction", ha="right", va="top",
                fontsize=9.5, color=INK)
    if len(xs) > 12:
        ax.set_xlim(min(xs) - 0.6, min(max(xs), 20) + 0.6)

    # ---- (b) median |F| across the grid --------------------------------
    ax = axes[0][1]
    ns = cfg["grid_n"]
    ps = cfg["grid_p_bi"]
    look = {(c["n"], c["p_bi"]): c for c in cells}
    mat = [[look.get((n, p), {}).get("frontier_median", float("nan")) for p in ps]
           for n in ns]
    im = ax.imshow(mat, cmap=BLUE_CMAP, aspect="auto", origin="upper")
    ax.set_xticks(range(len(ps)), [f"{p:g}" for p in ps])
    ax.set_yticks(range(len(ns)), [str(n) for n in ns])
    ax.set_xlabel("p_bi", color=SECONDARY, fontsize=10)
    ax.set_ylabel("n (vertices)", color=SECONDARY, fontsize=10)
    ax.set_title("(b)  Median |F| per cell\n(annotated: median |F| / k-truncation rate)",
                 color=INK, fontsize=11, loc="left", pad=10)
    ax.grid(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    vals = [v for row in mat for v in row if v == v]
    lo, hi = (min(vals), max(vals)) if vals else (0, 1)
    for i, n in enumerate(ns):
        for j, p in enumerate(ps):
            c = look.get((n, p))
            if not c or c.get("instances", 0) == 0:
                continue
            v = c["frontier_median"]
            tr = c["acceptance"].get("truncation_rate_given_valid")
            shade = (v - lo) / (hi - lo) if hi > lo else 0.5
            ax.text(j, i, f"{v:g}\n{'' if tr is None else f'{100*tr:.0f}% cut'}",
                    ha="center", va="center", fontsize=9,
                    color="#ffffff" if shade > 0.55 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelsize=8)

    # ---- (c) frontier element sizes ------------------------------------
    ax = axes[1][0]
    _style(ax)
    esh = pooled["element_size_hist"]
    xs = [int(k) for k in esh]
    ys = [esh[k] for k in esh]
    tot = sum(ys)
    ax.bar(xs, [100 * v / tot for v in ys], color=SERIES_1, width=0.72,
           zorder=3, linewidth=0)
    ax.set_xlabel("|A|  (size of a frontier element, in bidirected edges)",
                  color=SECONDARY, fontsize=10)
    ax.set_ylabel("% of frontier elements", color=SECONDARY, fontsize=10)
    ax.set_title(f"(c)  Sizes of frontier elements   (N = {tot:,})",
                 color=INK, fontsize=11, loc="left", pad=10)
    _int_x(ax)
    ax.annotate(f"mean size {pooled['element_size_mean']:g}",
                xy=(0.97, 0.93), xycoords="axes fraction", ha="right", va="top",
                fontsize=9.5, color=INK)

    # ---- (d) vacuity / cardinality-baseline diagnostics -----------------
    ax = axes[1][1]
    _style(ax)
    labels = [f"{c['n']}/{c['p_bi']:g}" for c in cells]
    idx = range(len(cells))
    w = 0.4
    a = [100 * c["frac_frontier_eq_1"] for c in cells]
    b = [100 * (derived_cells.get((c["n"], c["p_bi"]), {})
                .get("frac_all_same_size_given_ge_2") or 0) for c in cells]
    ax.bar([i - w / 2 for i in idx], a, width=w, color=SERIES_1, zorder=3,
           linewidth=0, label="|F| = 1  (nothing to rank)")
    ax.bar([i + w / 2 for i in idx], b, width=w, color=SERIES_2, zorder=3,
           linewidth=0,
           label="all elements same size, given |F| $\\geq$ 2\n(cardinality baseline blind)")
    ax.set_xticks(list(idx), labels, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("cell  (n / p_bi)", color=SECONDARY, fontsize=10)
    ax.set_ylabel("% of instances", color=SECONDARY, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_title("(d)  How often is the ranking problem degenerate?",
                 color=INK, fontsize=11, loc="left", pad=10)
    leg = ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for t in leg.get_texts():
        t.set_color(SECONDARY)

    fig.tight_layout(pad=1.6)
    out_png = ROOT / "figures" / f"{out_stem}.png"
    out_pdf = ROOT / "figures" / f"{out_stem}.pdf"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor=SURFACE)
    fig.savefig(out_pdf, facecolor=SURFACE)
    print(f"wrote {out_png}")
    print(f"wrote {out_pdf}")


if __name__ == "__main__":
    main()
