"""Plottable data for the scale-experiment figure.

Per model and graph size: accuracy and false-claim rate with percentile bootstrap
CIs over instances, recomputed from the per-instance records rather than the
metrics JSONs (PROVENANCE.md section 1).

The two denominators differ by a factor of two and are reported separately:
accuracy is over all scored instances in the cell, about 100; false-claim rate is
over the non-identifiable scored instances, about 50, since a false claim is only
possible there. The false-claim CI is correspondingly wider, and the CSV carries
both counts so error bars can be sized from the right one.

Writes results/08_scale_figure.csv.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 20260914
N_BOOT = 10_000
SIZES = [10, 15, 20, 30, 40, 50]

SOURCES = {
    "gemini-3.7-flash": ROOT / "results" / "08_scale__gemini-3.7-flash__verdict__t32768.jsonl",
    "gemini-3.1-pro-preview": ROOT / "results" / "08_scale__gemini-3.1-pro-preview__verdict__t32768.jsonl",
    "gpt-5.5-2026-04-23": ROOT / "results" / "10_vendor2__gpt-5.5-2026-04-23__scale__t32768.jsonl",
}


def boot_ci(flags: list[int], rng: random.Random) -> tuple[float | None, float | None]:
    """Percentile bootstrap of a mean over 0/1 flags."""
    n = len(flags)
    if n == 0:
        return None, None
    means = sorted(
        sum(flags[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT)
    )
    return means[int(0.025 * N_BOOT)], means[int(0.975 * N_BOOT) - 1]


def cell(rows: list[dict], rng: random.Random) -> dict:
    usable = [r for r in rows if r.get("predicted_identifiable") is not None]
    correct = [int(r["predicted_identifiable"] == r["identifiable"]) for r in usable]
    nonid = [r for r in usable if not r["identifiable"]]
    fc = [int(r["predicted_identifiable"]) for r in nonid]
    acc_lo, acc_hi = boot_ci(correct, rng)
    fc_lo, fc_hi = boot_ci(fc, rng)
    r4 = lambda v: None if v is None else round(v, 4)  # noqa: E731
    return dict(
        n_sent=len(rows),
        n_scored=len(usable),
        n_nonid=len(nonid),
        accuracy=r4(sum(correct) / len(correct)) if correct else None,
        acc_ci_lo=r4(acc_lo), acc_ci_hi=r4(acc_hi),
        false_claim_rate=r4(sum(fc) / len(fc)) if fc else None,
        fc_ci_lo=r4(fc_lo), fc_ci_hi=r4(fc_hi),
        n_false_claims=sum(fc),
        truncation_rate=r4(sum(1 for r in rows if r.get("truncated")) / len(rows)) if rows else None,
        unparseable_rate=r4((len(rows) - len(usable)) / len(rows)) if rows else None,
    )


def main() -> None:
    rng = random.Random(SEED)
    out = []
    for model, path in SOURCES.items():
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
                if l.strip()]
        for s in SIZES:
            out.append(dict(model=model, size=s,
                            **cell([r for r in rows if r["size_cell"] == s], rng)))
        out.append(dict(model=model, size="all", **cell(rows, rng)))

    dest = ROOT / "results" / "08_scale_figure.csv"
    with dest.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    print(f"{'model':24s} {'size':>4} {'n_sc':>4} {'n_non':>5} {'acc':>6} {'[ci]':>15} "
          f"{'fc':>6} {'[ci]':>15} {'#fc':>3} {'trunc':>5}")
    for r in out:
        print(f"{r['model']:24s} {str(r['size']):>4} {r['n_scored']:>4} {r['n_nonid']:>5} "
              f"{r['accuracy']:>6.3f} [{r['acc_ci_lo']:.3f},{r['acc_ci_hi']:.3f}] "
              f"{r['false_claim_rate']:>6.3f} [{r['fc_ci_lo']:.3f},{r['fc_ci_hi']:.3f}] "
              f"{r['n_false_claims']:>3} {r['truncation_rate']:>5.2f}")
    print(f"\nwrote {dest}  (seed {SEED}, {N_BOOT} bootstrap resamples, percentile 2.5/97.5)")


if __name__ == "__main__":
    main()
