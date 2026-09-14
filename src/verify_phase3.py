"""Independent re-verification of results/03_instances.jsonl.

Every invariant below was also enforced during construction. This re-checks them
from the written file against the oracle, so a bug in the builder's bookkeeping
cannot silently define the ground truth the whole of Phase 4 rests on.

Checks per instance:
  1. real and spurious edge sets are disjoint and together are exactly the
     bidirected edges of the stored graph
  2. every real edge is a bidirected edge of the stored projected graph
  3. Q is NOT identifiable in the stored graph (all instances are broken)
  4. gating_label agrees with a fresh oracle call on the projected graph
  5. repairable  -> gold is spurious-only, admissible, and minimal
                    (no single edge can be put back)
  6. unrepairable -> deleting EVERY spurious edge still leaves Q unidentifiable,
                    which is what certifies "abstain"
  7. counts of gold-consistent / deletes-real frontier elements match the file
  8. a sampled frontier element is admissible and minimal

Run:  python src/verify_phase3.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from graphs import ADMG  # noqa: E402
from oracle import Oracle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _tup(e):
    return tuple(sorted(e))


def check(inst: dict, o: Oracle, rng: random.Random) -> list[str]:
    bad = []
    g = ADMG.from_dict(inst["graph"])
    gp = ADMG.from_dict(inst["projected_graph"])
    x, y = [inst["x"]], [inst["y"]]
    real = {_tup(e) for e in inst["real_edges"]}
    spur = {_tup(e) for e in inst["spurious_edges"]}
    bi = set(g.bidirected)

    if real & spur:
        bad.append(f"real and spurious overlap: {sorted(real & spur)}")
    if real | spur != bi:
        bad.append(
            f"real|spurious != bidirected(G); missing {sorted(bi - (real | spur))}, "
            f"extra {sorted((real | spur) - bi)}"
        )
    if not real <= set(gp.bidirected):
        bad.append("a 'real' edge is not in the projected graph")

    if o.is_identifiable(g, x, y):
        bad.append("instance is identifiable; it should be broken")

    proj_id = o.is_identifiable(gp, x, y)
    expect = "repairable" if proj_id else "unrepairable"
    if inst["gating_label"] != expect:
        bad.append(f"gating_label={inst['gating_label']} but projected graph says {expect}")

    if inst["gating_label"] == "repairable":
        gold = {_tup(e) for e in (inst["gold"] or [])}
        if not gold:
            bad.append("repairable instance has no gold")
        elif not gold <= spur:
            bad.append("gold contains a real edge")
        else:
            if not o.is_identifiable(g.remove_bidirected(gold), x, y):
                bad.append("gold is not admissible")
            for e in sorted(gold):
                if o.is_identifiable(g.remove_bidirected(gold - {e}), x, y):
                    bad.append(f"gold not minimal: can put back {e}")
    else:
        # certifies abstention: no spurious-only deletion can ever work, because
        # the maximal spurious-only deletion already fails and Adm is upward closed
        if spur and o.is_identifiable(g.remove_bidirected(spur), x, y):
            bad.append("unrepairable but deleting all spurious edges identifies Q")
        if inst["n_frontier_gold_consistent"] != 0:
            bad.append("unrepairable instance claims a gold-consistent element")

    fr = [{_tup(e) for e in elem} for elem in inst["frontier"]]
    n_ok = sum(1 for f in fr if not (f & real))
    n_bad = sum(1 for f in fr if f & real)
    if n_ok != inst["n_frontier_gold_consistent"]:
        bad.append(f"n_frontier_gold_consistent {inst['n_frontier_gold_consistent']} != {n_ok}")
    if n_bad != inst["n_frontier_deletes_real"]:
        bad.append(f"n_frontier_deletes_real {inst['n_frontier_deletes_real']} != {n_bad}")

    if fr:
        f = fr[rng.randrange(len(fr))]
        if not o.is_identifiable(g.remove_bidirected(f), x, y):
            bad.append("sampled frontier element is not admissible")
        for e in sorted(f):
            if o.is_identifiable(g.remove_bidirected(f - {e}), x, y):
                bad.append(f"sampled frontier element not minimal: can put back {e}")
                break
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--seed", type=int, default=20260815)
    args = ap.parse_args()

    path = ROOT / "results" / "03_instances.jsonl"
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit:
        rows = rows[: args.limit]

    o = Oracle()
    rng = random.Random(args.seed)
    failures = []
    for i, inst in enumerate(rows):
        problems = check(inst, o, rng)
        if problems:
            failures.append(dict(line=i + 1, network=inst["network"],
                                 label=inst["gating_label"], problems=problems))

    report = dict(
        instances_checked=len(rows),
        instances_with_violations=len(failures),
        total_violations=sum(len(f["problems"]) for f in failures),
        all_invariants_hold=len(failures) == 0,
        failures=failures[:20],
        oracle=o.stats(),
    )
    out = ROOT / "results" / "03_verification.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"checked {report['instances_checked']} instances")
    print(f"instances with violations: {report['instances_with_violations']}")
    print(f"total violations: {report['total_violations']}")
    print(f"ALL INVARIANTS HOLD: {report['all_invariants_hold']}")
    for f in failures[:10]:
        print(" ", f["line"], f["network"], f["label"], f["problems"])
    print(f"oracle: {report['oracle']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
