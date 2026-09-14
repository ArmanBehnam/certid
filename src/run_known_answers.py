"""Run every published known-answer case through both backends.

Reports, per case: what each package said, what the paper said, and whether they
match. A case where BOTH packages agree with each other but DISAGREE with the
published verdict is the shared-lineage failure this set exists to detect, and is
called out separately and loudly.

Writes results/01_known_answers.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from graphs import ADMG  # noqa: E402
from known_answers import ALL_CASES  # noqa: E402
from oracle import _ananke_identifiable, _y0_estimand  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def run() -> dict:
    rows = []
    for case in ALL_CASES:
        g = ADMG.create(case["vertices"], case["directed"], case["bidirected"])
        row = {
            "name": case["name"],
            "source": case["source"],
            "locator": case["locator"],
            "graph": g.to_dict(),
            "graph_str": str(g),
            "query": f"P({case['outcomes']} | do({case['treatments']}))",
            "published_verdict": case["expected"],
            "published_quote": case["quote"],
            "published_estimand": case["estimand"],
        }
        try:
            row["ananke"] = _ananke_identifiable(g, case["treatments"], case["outcomes"])
        except Exception as e:  # noqa: BLE001
            row["ananke"] = f"ERROR: {type(e).__name__}: {e}"
        try:
            est = _y0_estimand(g, case["treatments"], case["outcomes"])
            row["y0"] = est is not None
            row["y0_estimand"] = str(est) if est is not None else None
        except Exception as e:  # noqa: BLE001
            row["y0"] = f"ERROR: {type(e).__name__}: {e}"
            row["y0_estimand"] = None

        row["ananke_matches_paper"] = row["ananke"] == case["expected"]
        row["y0_matches_paper"] = row["y0"] == case["expected"]
        row["packages_agree"] = row["ananke"] == row["y0"]
        row["SHARED_LINEAGE_FAILURE"] = (
            row["packages_agree"] and not row["ananke_matches_paper"]
        )
        rows.append(row)
    return {"n_cases": len(rows), "cases": rows}


def main() -> None:
    report = run()
    rows = report["cases"]
    report["summary"] = {
        "n_cases": len(rows),
        "ananke_matches_paper": sum(1 for r in rows if r["ananke_matches_paper"]),
        "y0_matches_paper": sum(1 for r in rows if r["y0_matches_paper"]),
        "packages_agree_with_each_other": sum(1 for r in rows if r["packages_agree"]),
        "shared_lineage_failures": sum(1 for r in rows if r["SHARED_LINEAGE_FAILURE"]),
        "package_vs_package_disagreements": sum(1 for r in rows if not r["packages_agree"]),
    }
    out = ROOT / "results" / "01_known_answers.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"{'case':22s} {'paper':6s} {'ananke':7s} {'y0':7s} match")
    print("-" * 62)
    for r in rows:
        flag = ""
        if r["SHARED_LINEAGE_FAILURE"]:
            flag = "  <<< BOTH PACKAGES DISAGREE WITH PAPER"
        elif not r["packages_agree"]:
            flag = "  <<< PACKAGES DISAGREE WITH EACH OTHER"
        ok = "OK" if (r["ananke_matches_paper"] and r["y0_matches_paper"]) else "**FAIL**"
        print(f"{r['name']:22s} {str(r['published_verdict']):6s} "
              f"{str(r['ananke']):7s} {str(r['y0']):7s} {ok}{flag}")
    print("-" * 62)
    print(json.dumps(report["summary"], indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
