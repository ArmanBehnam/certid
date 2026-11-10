"""Print correct/checked counts from grade_estimands.py output files.

Run:
    python src/summarize_estimand_grades.py results/rebuttal/estimand_grades__*.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def summarize(path: str) -> None:
    rs = json.loads(Path(path).read_text(encoding="utf-8"))
    p = [r for r in rs if r.get("parse") == "ok"]
    oc = [r for r in p if r["orig"].get("checked")]
    ec = [r for r in p if r["ext"].get("checked")]
    o_ok = sum(r["orig"]["correct"] for r in oc)
    e_ok = sum(r["ext"]["correct"] for r in ec)
    print(path, "claims", len(rs), "parsed", len(p))
    print("  orig: checked %d correct %d (%.1f%%), unchecked %d (%.1f%%)"
          % (len(oc), o_ok, 100 * o_ok / len(oc), len(p) - len(oc), 100 * (len(p) - len(oc)) / len(p)))
    print("  ext : checked %d correct %d (%.1f%%), unchecked %d (%.1f%%), ancestral %d"
          % (len(ec), e_ok, 100 * e_ok / len(ec), len(p) - len(ec), 100 * (len(p) - len(ec)) / len(p),
             sum(r["ext"]["scope"] == "ancestral" for r in ec)))
    dis = [r["instance_id"] for r in p if r["orig"].get("checked") and r["ext"].get("checked")
           and r["orig"]["correct"] != r["ext"]["correct"]]
    print("  orig/ext disagree:", dis)
    print("  ext refuted:", [(r["instance_id"], "%.1e" % r["ext"]["max_abs_diff"])
                             for r in ec if not r["ext"]["correct"]])
    print("  not parsed:", [(r["instance_id"], r["parse"]) for r in rs if r.get("parse") != "ok"])


if __name__ == "__main__":
    for f in sys.argv[1:]:
        summarize(f)
