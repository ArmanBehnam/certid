"""String-match counterfactual and formula length: model estimands against ID's.

For every estimand that the original check grades correct, y0's estimand for
the same query is converted to the DSL and graded the same way; instances where
y0's estimand fails are excluded. The rest are compared in a canonical form
(factors sorted, nested products flattened). Reports how many numerically
correct model estimands differ from ID's expression as a string, and median
formula length in characters and in probability terms.

Takes triples NAME RESULTS GRADES, where GRADES is grade_estimands.py output for
RESULTS.

Run:
    python src/estimand_string_match.py \
        flash results/06_idbench__gemini-3.7-flash__named.jsonl \
              results/rebuttal/estimand_grades__gemini-3.7-flash__main.json \
        [NAME RESULTS GRADES ...] [--out results/rebuttal/estimand_string_match.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import y0.dsl as d  # noqa: E402

from graphs import ADMG  # noqa: E402
from oracle import _y0_estimand  # noqa: E402
from run_idbench import check_estimand  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def to_dsl(e):
    if isinstance(e, d.Probability):
        dist = e.distribution
        return dict(type="p", vars=[v.name for v in dist.children],
                    given=[v.name for v in dist.parents])
    if isinstance(e, d.Sum):
        return dict(type="sum", over=[v.name for v in e.ranges], body=to_dsl(e.expression))
    if isinstance(e, d.Product):
        return dict(type="product", factors=[to_dsl(x) for x in e.expressions])
    if isinstance(e, d.Fraction):
        return dict(type="fraction", num=to_dsl(e.numerator), den=to_dsl(e.denominator))
    raise ValueError(type(e).__name__)


def canon(n):
    t = n["type"]
    if t == "p":
        return "P(%s|%s)" % (",".join(sorted(n.get("vars") or [n["var"]])),
                             ",".join(sorted(n.get("given", []))))
    if t == "product":
        fs = []
        for f in n["factors"]:
            c = canon(f)
            fs.extend(c[1:-1].split("*") if f["type"] == "product" else [c])
        return "[" + "*".join(sorted(fs)) + "]" if len(fs) > 1 else fs[0]
    if t == "sum":
        return "S{%s}(%s)" % (",".join(sorted(n["over"])), canon(n["body"]))
    if t == "fraction":
        return "(%s)/(%s)" % (canon(n["num"]), canon(n["den"]))


def nterms(n):
    t = n["type"]
    if t == "p":
        return 1
    if t == "product":
        return sum(nterms(f) for f in n["factors"])
    if t == "sum":
        return nterms(n["body"])
    return nterms(n["num"]) + nterms(n["den"])


def compare(src: str, gfile: str) -> dict:
    rows = {}
    for line in open(src, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rows[r["instance_id"]] = r
    grades = json.loads(Path(gfile).read_text(encoding="utf-8"))
    same, ms, ys, mt, yt, excluded = 0, [], [], [], [], []
    for gr in grades:
        if not gr.get("orig", {}).get("correct"):
            continue
        r = rows[gr["instance_id"]]
        g = ADMG.from_dict(r["graph"])
        ref = to_dsl(_y0_estimand(g, [r["x"]], [r["y"]]))
        if not check_estimand(r, ref).get("correct"):
            excluded.append(gr["instance_id"])
            continue
        if canon(ref) == canon(gr["node"]):
            same += 1
        ms.append(len(canon(gr["node"])))
        ys.append(len(canon(ref)))
        mt.append(nterms(gr["node"]))
        yt.append(nterms(ref))
    n = len(ms)
    return dict(compared=n, identical=same, differ=n - same, differ_frac=(n - same) / n,
                excluded_y0_wrong=excluded,
                median_chars_model=statistics.median(ms), median_chars_id=statistics.median(ys),
                median_terms_model=statistics.median(mt), median_terms_id=statistics.median(yt),
                model_shorter_frac=sum(a < b for a, b in zip(ms, ys)) / n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("triples", nargs="+", help="NAME RESULTS GRADES, repeated")
    ap.add_argument("--out", default=str(ROOT / "results" / "rebuttal" / "estimand_string_match.json"))
    a = ap.parse_args()
    if len(a.triples) % 3:
        ap.error("arguments must come in NAME RESULTS GRADES triples")
    out = {}
    for name, src, gfile in zip(a.triples[0::3], a.triples[1::3], a.triples[2::3]):
        out[name] = compare(src, gfile)
        print(name, out[name], flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
