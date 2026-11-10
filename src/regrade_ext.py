"""Re-grade stored model estimands with the current extended check.

For every scored rebuttal run, each estimand that was checked at scoring time is
graded again with check_estimand_ext at its defaults (seeds 101-104, tolerance
1e-12). The earlier grade (seeds 101-102, tolerance 1e-9) moves to
estimand_check_ext_v1. Rows that already carry estimand_check_ext_v1 were scored
with both checks and are left alone, so the script can be rerun. The metrics
file of each run gets both summaries.

--report compares the two grades in every scored run and writes
results/rebuttal/regrade_ext.json: correct/checked per model and run under each
grade, and every instance whose grade changed.

Run:
    python src/regrade_ext.py [--skip R1:gemini-3.8-flash ...] [--workers N]
    python src/regrade_ext.py --report
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from estimand_ext import EXT_SEEDS, EXT_TOL, check_estimand_ext  # noqa: E402
from summarize_rebuttal import OUT, PLAN, SETS, jsonl, slug  # noqa: E402

OLD, NEW = "estimand_check_ext_v1", "estimand_check_ext"


def runs():
    for tag, models in PLAN.items():
        for model in models:
            name = slug(model, *SETS[tag])
            path = OUT / f"{name}.jsonl"
            if path.exists():
                yield tag, model, name, path


def eligible(r: dict) -> bool:
    return bool(r["identifiable"] and r.get("predicted_identifiable") and r.get("estimand_node"))


def iid(r: dict) -> str:
    return str(r.get("instance_id", r.get("instance_index")))


def summary(rows: list[dict], field: str) -> dict:
    tp = [r for r in rows if r["identifiable"] and r.get("predicted_identifiable")]
    checked = [r for r in tp if (r.get(field) or {}).get("checked")]
    return dict(
        numerically_checked=len(checked),
        numerically_correct=sum(1 for r in checked if r[field]["correct"]),
        not_checked=collections.Counter(
            (r.get(field) or {}).get("reason", "no estimand")
            for r in tp if not (r.get(field) or {}).get("checked")).most_common(),
    )


def regrade(args) -> None:
    skip = set(args.skip)
    for tag, model, name, path in runs():
        if f"{tag}:{model}" in skip:
            print(tag, model, "skipped")
            continue
        rows = jsonl(path)
        todo = [i for i, r in enumerate(rows) if eligible(r) and OLD not in r]
        if not todo:
            print(tag, model, "nothing to regrade")
            continue
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(check_estimand_ext, rows[i], rows[i]["estimand_node"]): i
                    for i in todo}
            for fut in cf.as_completed(futs):
                i = futs[fut]
                try:
                    res = fut.result()
                except Exception as e:  # noqa: BLE001
                    res = dict(checked=False, reason=f"worker failed: {type(e).__name__}: {e}")
                rows[i][OLD] = rows[i].get(NEW)
                rows[i][NEW] = res
        for r in rows:
            r.setdefault(OLD, None)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        os.replace(tmp, path)
        mpath = OUT / f"metrics__{name}.json"
        if mpath.exists():
            m = json.loads(mpath.read_text(encoding="utf-8"))
            m["estimand"]["ext"] = summary(rows, NEW)
            m["estimand"]["ext_v1"] = summary(rows, OLD)
            mpath.write_text(json.dumps(m, indent=2), encoding="utf-8")
        print(tag, model, "regraded", len(todo), flush=True)


def report(args) -> None:
    out = []
    for tag, model, name, path in runs():
        rows = jsonl(path)
        tp = [r for r in rows if r["identifiable"] and r.get("predicted_identifiable")]
        missing = sum(1 for r in tp if eligible(r) and OLD not in r)
        old, new = summary(rows, OLD), summary(rows, NEW)
        changed = []
        for r in tp:
            a, b = r.get(OLD) or {}, r.get(NEW) or {}
            ka = a.get("correct") if a.get("checked") else None
            kb = b.get("correct") if b.get("checked") else None
            if ka != kb:
                bad = [c for c in b.get("comparisons", [])
                       if c["max_abs_diff"] >= EXT_TOL or c["nonoutcome_spread"] >= EXT_TOL]
                changed.append(dict(
                    id=iid(r), old=ka, new=kb,
                    old_max_abs_diff=a.get("max_abs_diff"), new_max_abs_diff=b.get("max_abs_diff"),
                    new_max_nonoutcome_spread=b.get("max_nonoutcome_spread"),
                    failing=[(c["seed"], c["do"]) for c in bad],
                    reason=None if b.get("checked") else b.get("reason")))
        out.append(dict(run=tag, model=model, not_regraded=missing,
                        old=dict(correct=old["numerically_correct"], checked=old["numerically_checked"]),
                        new=dict(correct=new["numerically_correct"], checked=new["numerically_checked"]),
                        changed=changed))
    rep = dict(old_settings=dict(seeds=[101, 102], tol=1e-9),
               new_settings=dict(seeds=EXT_SEEDS, tol=EXT_TOL), runs=out)
    (OUT / "regrade_ext.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    for r in out:
        print(r["run"], r["model"], "old %d/%d" % (r["old"]["correct"], r["old"]["checked"]),
              "new %d/%d" % (r["new"]["correct"], r["new"]["checked"]),
              "changed", len(r["changed"]), "not regraded", r["not_regraded"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--skip", nargs="*", default=[], help="TAG:model runs to leave alone")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    report(args) if args.report else regrade(args)


if __name__ == "__main__":
    main()
