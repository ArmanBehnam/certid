"""Run the PyPI `causaleffect` port on the shared instance set and classify its outcomes."""
import json
from pathlib import Path
from collections import Counter

from causaleffect import ID, createGraph
from causaleffect.id import HedgeFound, NoCaseTriggered

here = Path(__file__).parent
rows = json.loads((here / "causaleffect_input.json").read_text(encoding="utf-8"))

tally = Counter()
detail = []
for r in rows:
    g = r["graph"]
    edges = [f"{u}->{v}" for u, v in g["directed"]] + [f"{u}<->{v}" for u, v in g["bidirected"]]
    consensus = r["y0"]           # y0 and ananke agree on every row (verified upstream)
    outcome, verdict, err = None, None, None
    try:
        G = createGraph(edges)
        ID({r["y"]}, {r["x"]}, G)
        outcome, verdict = "returned_expression", True
    except HedgeFound as e:
        outcome, verdict, err = "HedgeFound", False, str(e)[:120]
    except NoCaseTriggered as e:
        outcome, verdict, err = "NoCaseTriggered", None, str(e)[:120]
    except Exception as e:
        outcome, verdict, err = f"OTHER:{type(e).__name__}", None, str(e)[:120]
    agree = (verdict == consensus) if verdict is not None else None
    tally[(outcome, consensus, agree)] += 1
    detail.append(dict(outcome=outcome, verdict=verdict, consensus=consensus,
                       agree=agree, err=err, x=r["x"], y=r["y"], graph=g))

print(f"instances: {len(rows)}")
print(f"{'outcome':28s} {'consensus_ID':13s} {'agrees':7s} count")
for (o, c, a), n in sorted(tally.items(), key=lambda kv: -kv[1]):
    print(f"{o:28s} {str(c):13s} {str(a):7s} {n}")

clean = [d for d in detail if d["verdict"] is not None]
print(f"\nclean verdicts: {len(clean)}/{len(rows)}")
if clean:
    print(f"  agreements with y0/ananke consensus: {sum(1 for d in clean if d['agree'])}/{len(clean)}")
    bad = [d for d in clean if not d["agree"]]
    print(f"  DISAGREEMENTS: {len(bad)}")
    for d in bad[:5]:
        print("   ", json.dumps(d["graph"]), d["x"], "->", d["y"],
              "causaleffect:", d["verdict"], "consensus:", d["consensus"])
amb = [d for d in detail if d["verdict"] is None]
print(f"\nambiguous/crash: {len(amb)}")
ambc = Counter((d["outcome"], d["consensus"]) for d in amb)
for k, v in sorted(ambc.items(), key=lambda kv: -kv[1]):
    print("   ", k, v)

(here / "causaleffect_output.json").write_text(json.dumps(detail, indent=1), encoding="utf-8")
