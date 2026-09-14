"""Phase 0 probe: survey the available ID implementations.

Answers, for each candidate implementation:
  1. Does it implement ID for ADMGs with bidirected edges?
  2. Does it expose the hedge / failure witness, or only success/failure?
  3. What is its input graph format?

and measures:
  * agreement with published-canonical answers on hand-encoded classics
  * pairwise agreement across implementations on random ADMGs
  * per-call latency

Writes JSON to results/00_implementations_probe.json. No numbers in the
write-up may come from anywhere but this file.

Run:  python src/probe_implementations.py
"""

from __future__ import annotations

import json
import platform
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from graphs import ADMG, to_ananke, to_y0  # noqa: E402

SEED = 20260815
ROOT = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------- backends


def id_ananke(g: ADMG, x: str, y: str) -> bool:
    from ananke.identification import OneLineID

    return bool(OneLineID(graph=to_ananke(g), treatments=[x], outcomes=[y]).id())


def id_y0(g: ADMG, x: str, y: str) -> bool:
    from y0.algorithm.identify import identify_outcomes
    from y0.dsl import Variable

    res = identify_outcomes(to_y0(g), treatments={Variable(x)}, outcomes={Variable(y)})
    return res is not None


def hedge_y0(g: ADMG, x: str, y: str):
    """y0 raises Unidentifiable(districts, districts_without_treatment) at ID line 5.

    Those two c-components are the witness from which a hedge is recoverable.
    """
    from y0.algorithm.identify import Unidentifiable, identify
    from y0.algorithm.identify.utils import Identification
    from y0.dsl import Variable

    try:
        identify(
            Identification.from_expression(
                graph=to_y0(g),
                query=__import__("y0.dsl", fromlist=["P"]).P(
                    Variable(y) @ Variable(x)
                ),
            )
        )
        return None
    except Unidentifiable as e:
        return [str(a) for a in e.args]


BACKENDS = {"ananke": id_ananke, "y0": id_y0}


# ------------------------------------------------------- known-answer cases
#
# provenance: "canonical" = textbook result, unambiguous and independently
# checkable by hand.  Nothing here is taken from a package's own test suite.

CANONICAL = [
    dict(
        name="bow_arc",
        note="Pearl's bow arc. The archetypal non-identifiable instance.",
        vertices=["X", "Y"],
        directed=[["X", "Y"]],
        bidirected=[["X", "Y"]],
        x="X",
        y="Y",
        expected=False,
    ),
    dict(
        name="front_door",
        note="Pearl (1995) front-door criterion; P(y|do(x)) has a closed form.",
        vertices=["X", "M", "Y"],
        directed=[["X", "M"], ["M", "Y"]],
        bidirected=[["X", "Y"]],
        x="X",
        y="Y",
        expected=True,
    ),
    dict(
        name="instrumental_variable",
        note="IV graph. P(y|do(x)) is not nonparametrically identifiable.",
        vertices=["Z", "X", "Y"],
        directed=[["Z", "X"], ["X", "Y"]],
        bidirected=[["X", "Y"]],
        x="X",
        y="Y",
        expected=False,
    ),
    dict(
        name="markovian_chain",
        note="No latent confounding: everything is identifiable (truncated factorisation).",
        vertices=["X", "M", "Y"],
        directed=[["X", "M"], ["M", "Y"]],
        bidirected=[],
        x="X",
        y="Y",
        expected=True,
    ),
    dict(
        name="y_not_descendant",
        note="Y is not a descendant of X, so P(y|do(x)) = P(y).",
        vertices=["X", "Y"],
        directed=[],
        bidirected=[["X", "Y"]],
        x="X",
        y="Y",
        expected=True,
    ),
    dict(
        name="backdoor_observed",
        note="Observed confounder Z: backdoor adjustment applies.",
        vertices=["Z", "X", "Y"],
        directed=[["Z", "X"], ["Z", "Y"], ["X", "Y"]],
        bidirected=[],
        x="X",
        y="Y",
        expected=True,
    ),
]


def run_canonical() -> list[dict]:
    out = []
    for case in CANONICAL:
        g = ADMG.create(case["vertices"], case["directed"], case["bidirected"])
        row = {k: case[k] for k in ("name", "note", "expected")}
        row["graph"] = str(g)
        for bname, fn in BACKENDS.items():
            try:
                row[bname] = fn(g, case["x"], case["y"])
                row[f"{bname}_matches_expected"] = row[bname] == case["expected"]
            except Exception as e:  # noqa: BLE001
                row[bname] = f"ERROR: {type(e).__name__}: {e}"
                row[f"{bname}_matches_expected"] = False
        out.append(row)
    return out


# ------------------------------------------------------- random cross-check


def random_admg(rng: random.Random, n: int, p_dir: float, p_bi: float) -> ADMG:
    """Erdos-Renyi ADMG over a random topological order."""
    order = [f"V{i}" for i in range(n)]
    rng.shuffle(order)
    directed, bidirected = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p_dir:
                directed.append((order[i], order[j]))
            if rng.random() < p_bi:
                bidirected.append((order[i], order[j]))
    return ADMG.create(order, directed, bidirected)


def run_cross_check(n_instances: int, nmin: int = 4, nmax: int = 9) -> dict:
    rng = random.Random(SEED)
    disagreements, errors = [], []
    n_id = 0
    checked = 0
    for _ in range(n_instances):
        n = rng.randint(nmin, nmax)
        g = random_admg(rng, n, rng.uniform(0.2, 0.5), rng.uniform(0.1, 0.4))
        # X an ancestor of Y, both single vertices
        pairs = [
            (a, b)
            for a in g.vertices
            for b in g.vertices
            if a != b and b in g.descendants([a])
        ]
        if not pairs:
            continue
        x, y = pairs[rng.randrange(len(pairs))]
        results, failed = {}, False
        for bname, fn in BACKENDS.items():
            try:
                results[bname] = fn(g, x, y)
            except Exception as e:  # noqa: BLE001
                errors.append(
                    dict(
                        backend=bname,
                        graph=g.to_dict(),
                        x=x,
                        y=y,
                        error=f"{type(e).__name__}: {e}",
                    )
                )
                failed = True
        if failed:
            continue
        checked += 1
        vals = sorted(set(results.values()))
        if len(vals) > 1:
            disagreements.append(dict(graph=g.to_dict(), x=x, y=y, results=results))
        elif vals[0]:
            n_id += 1
    return dict(
        instances_requested=n_instances,
        instances_compared=checked,
        n_identifiable=n_id,
        n_not_identifiable=checked - n_id,
        n_disagreements=len(disagreements),
        disagreement_rate=(len(disagreements) / checked) if checked else None,
        disagreements=disagreements[:20],
        n_errors=len(errors),
        errors=errors[:20],
    )


# -------------------------------------------------------------- benchmarks


def run_benchmark(n_calls: int) -> dict:
    rng = random.Random(SEED + 1)
    graphs = []
    while len(graphs) < n_calls:
        g = random_admg(rng, 8, 0.35, 0.25)
        pairs = [
            (a, b)
            for a in g.vertices
            for b in g.vertices
            if a != b and b in g.descendants([a])
        ]
        if pairs:
            graphs.append((g,) + pairs[rng.randrange(len(pairs))])
    out = {}
    for bname, fn in BACKENDS.items():
        t0 = time.perf_counter()
        ok = 0
        for g, x, y in graphs:
            try:
                fn(g, x, y)
                ok += 1
            except Exception:  # noqa: BLE001
                pass
        dt = time.perf_counter() - t0
        out[bname] = dict(
            n_calls=len(graphs),
            n_ok=ok,
            total_seconds=round(dt, 4),
            ms_per_call=round(1000 * dt / len(graphs), 4),
            calls_per_second=round(len(graphs) / dt, 1),
        )
    return out


# -------------------------------------------------------------- hedge probe


def run_hedge_probe() -> dict:
    g = ADMG.create(["X", "Y"], [["X", "Y"]], [["X", "Y"]])
    out = {}
    try:
        out["y0_hedge_bow_arc"] = hedge_y0(g, "X", "Y")
    except Exception as e:  # noqa: BLE001
        out["y0_hedge_bow_arc"] = f"ERROR: {type(e).__name__}: {e}"
    # ananke: inspect what a OneLineID exposes on failure
    try:
        from ananke.identification import OneLineID

        o = OneLineID(graph=to_ananke(g), treatments=["X"], outcomes=["Y"])
        out["ananke_id"] = bool(o.id())
        out["ananke_public_attrs"] = sorted(
            a for a in dir(o) if not a.startswith("_")
        )
        out["ananke_ystar"] = str(getattr(o, "ystar", None))
        out["ananke_fixing_orders"] = str(getattr(o, "fixing_orders", None))
    except Exception as e:  # noqa: BLE001
        out["ananke_error"] = f"{type(e).__name__}: {e}"
    return out


def versions() -> dict:
    import importlib.metadata as md

    out = {"python": sys.version, "platform": platform.platform()}
    for pkg in ("y0", "ananke-causal", "pgmpy", "sympy", "numpy", "pandas", "networkx"):
        try:
            out[pkg] = md.version(pkg)
        except Exception:  # noqa: BLE001
            out[pkg] = "not installed"
    return out


def main() -> None:
    n_cross = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    n_bench = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    nmin = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    nmax = int(sys.argv[4]) if len(sys.argv) > 4 else 9
    tag = sys.argv[5] if len(sys.argv) > 5 else ""
    report = {
        "seed": SEED,
        "config": {"n_cross": n_cross, "n_bench": n_bench, "nmin": nmin, "nmax": nmax},
        "versions": versions(),
        "canonical_cases": run_canonical(),
        "hedge_probe": run_hedge_probe(),
        "benchmark": run_benchmark(n_bench),
        "cross_check": run_cross_check(n_cross, nmin, nmax),
    }
    out = ROOT / "results" / f"00_implementations_probe{tag}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps(report["canonical_cases"], indent=2))
    print(json.dumps(report["benchmark"], indent=2))
    cc = dict(report["cross_check"])
    cc.pop("disagreements", None)
    cc.pop("errors", None)
    print(json.dumps(cc, indent=2))


if __name__ == "__main__":
    main()
