"""Numeric estimand check for every identifiable known-answer case.

For each case the paper calls identifiable:
  1. build N random discrete SCMs compatible with the ADMG (latents materialised),
  2. compute the exact ground-truth interventional distribution by mutilation,
  3. evaluate y0's returned estimand against the exact observational distribution,
  4. compare.

A correct estimand must match the truth in EVERY compatible SCM. One SCM where it
does not refutes it. This check is independent of both packages: the ground truth
comes from the SCM, not from any identification algorithm.

The harness itself is validated first on three closed forms whose correctness is
not in question (back-door adjustment, front-door, and naive conditioning, the
last of which must FAIL). If those validations do not come out right, nothing
below is trustworthy and the script says so.

Writes results/01_estimand_checks.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from estimand_eval import compare_to_truth  # noqa: E402
from graphs import ADMG  # noqa: E402
from known_answers import ALL_CASES  # noqa: E402
from oracle import _y0_estimand  # noqa: E402
from scm import make_scm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [101, 102, 103, 104, 105]
N_LEVELS = 2
TOL = 1e-9


def _marg(P, order, keep):
    idx = [order.index(v) for v in keep]
    ax = tuple(i for i in range(len(order)) if i not in idx)
    m = P.sum(axis=ax) if ax else P
    return np.transpose(m, tuple(np.argsort(np.argsort(idx))))


def validate_harness() -> dict:
    """Sanity checks on the SCM machinery, with known closed forms."""
    out = {}

    g = ADMG.create(["Z", "X", "Y"], [["Z", "X"], ["Z", "Y"], ["X", "Y"]], [])
    diffs_adj, diffs_naive = [], []
    for seed in SEEDS:
        s = make_scm(g, seed=seed, n_levels=N_LEVELS)
        P, o = s.observational(), list(g.vertices)
        truth = s.interventional({"X": 1}, ["Y"])
        PZ = _marg(P, o, ["Z"])
        PXYZ = _marg(P, o, ["X", "Y", "Z"])
        adj = sum(PXYZ[1, :, z] / PXYZ[1, :, z].sum() * PZ[z] for z in range(N_LEVELS))
        pxy = _marg(P, o, ["X", "Y"])
        diffs_adj.append(float(np.abs(truth - adj).max()))
        diffs_naive.append(float(np.abs(truth - pxy[1] / pxy[1].sum()).max()))
    out["backdoor_adjustment_max_diff"] = max(diffs_adj)
    out["backdoor_naive_conditioning_max_diff"] = max(diffs_naive)

    g = ADMG.create(["X", "M", "Y"], [["X", "M"], ["M", "Y"]], [["X", "Y"]])
    diffs_fd = []
    for seed in SEEDS:
        s = make_scm(g, seed=seed, n_levels=N_LEVELS)
        P, o = s.observational(), list(g.vertices)
        truth = s.interventional({"X": 1}, ["Y"])
        PXMY = _marg(P, o, ["X", "M", "Y"])
        PX = _marg(P, o, ["X"])
        fd = np.zeros(N_LEVELS)
        for m in range(N_LEVELS):
            pm_x = PXMY[1, m, :].sum() / PXMY[1, :, :].sum()
            inner = sum(
                PXMY[xp, m, :] / PXMY[xp, m, :].sum() * PX[xp] for xp in range(N_LEVELS)
            )
            fd += pm_x * inner
        diffs_fd.append(float(np.abs(truth - fd).max()))
    out["frontdoor_formula_max_diff"] = max(diffs_fd)

    out["harness_valid"] = bool(
        out["backdoor_adjustment_max_diff"] < TOL
        and out["frontdoor_formula_max_diff"] < TOL
        and out["backdoor_naive_conditioning_max_diff"] > 1e-4
    )
    return out


def check_case(case: dict) -> dict:
    g = ADMG.create(case["vertices"], case["directed"], case["bidirected"])
    order = list(g.vertices)
    row = {
        "name": case["name"],
        "source": case["source"],
        "graph_str": str(g),
        "query": f"P({case['outcomes']} | do({case['treatments']}))",
        "published_estimand": case["estimand"],
    }
    try:
        est = _y0_estimand(g, case["treatments"], case["outcomes"])
    except Exception as e:  # noqa: BLE001
        row["error"] = f"y0 raised: {type(e).__name__}: {e}"
        return row
    if est is None:
        row["error"] = "y0 says unidentifiable; no estimand to check"
        return row
    row["y0_estimand"] = str(est)

    do = {t: 1 for t in case["treatments"]}
    per_seed = []
    for seed in SEEDS:
        s = make_scm(g, seed=seed, n_levels=N_LEVELS)
        joint = s.observational()
        truth = s.interventional(do, list(case["outcomes"]))
        res = compare_to_truth(est, joint, order, do, list(case["outcomes"]), truth)
        res["seed"] = seed
        per_seed.append(res)
    row["per_seed"] = per_seed
    ok = [r for r in per_seed if r.get("ok")]
    if not ok:
        row["verdict"] = "COULD_NOT_EVALUATE"
        return row
    row["max_abs_diff_over_seeds"] = max(r["max_abs_diff"] for r in ok)
    row["max_nonoutcome_spread"] = max(r["nonoutcome_spread"] for r in ok)
    row["verdict"] = (
        "ESTIMAND_MATCHES_TRUTH"
        if row["max_abs_diff_over_seeds"] < TOL
        else "ESTIMAND_WRONG"
    )
    return row


def main() -> None:
    harness = validate_harness()
    print("harness validation:", json.dumps(harness, indent=2))
    if not harness["harness_valid"]:
        print("\n*** HARNESS VALIDATION FAILED - results below are not trustworthy ***")

    rows = [check_case(c) for c in ALL_CASES if c["expected"]]
    report = {
        "config": {"seeds": SEEDS, "n_levels": N_LEVELS, "tolerance": TOL},
        "harness_validation": harness,
        "cases": rows,
    }
    counts: dict[str, int] = {}
    for r in rows:
        counts[r.get("verdict", "ERROR")] = counts.get(r.get("verdict", "ERROR"), 0) + 1
    report["summary"] = counts
    out = ROOT / "results" / "01_estimand_checks.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n{'case':22s} {'max|diff|':>12s}  verdict")
    print("-" * 66)
    for r in rows:
        d = r.get("max_abs_diff_over_seeds")
        ds = f"{d:.3e}" if isinstance(d, float) else "-"
        print(f"{r['name']:22s} {ds:>12s}  {r.get('verdict', r.get('error', '?'))}")
    print("-" * 66)
    print(json.dumps(counts, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
