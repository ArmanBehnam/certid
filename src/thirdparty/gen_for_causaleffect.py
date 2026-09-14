"""Generate random ADMGs + y0/ananke verdicts, for cross-venv comparison with causaleffect."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ../src
from graphs import ADMG, to_ananke, to_y0

SEED = 777
N = int(sys.argv[1]) if len(sys.argv) > 1 else 500


def id_ananke(g, x, y):
    from ananke.identification import OneLineID
    return bool(OneLineID(graph=to_ananke(g), treatments=[x], outcomes=[y]).id())


def id_y0(g, x, y):
    from y0.algorithm.identify import identify_outcomes
    from y0.dsl import Variable
    return identify_outcomes(to_y0(g), treatments={Variable(x)}, outcomes={Variable(y)}) is not None


rng = random.Random(SEED)
rows = []
while len(rows) < N:
    n = rng.randint(4, 9)
    order = [f"V{i:02d}" for i in range(n)]   # zero-padded: no name is a prefix of another
    rng.shuffle(order)
    di, bi = [], []
    p_dir, p_bi = rng.uniform(0.2, 0.5), rng.uniform(0.1, 0.4)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p_dir: di.append((order[i], order[j]))
            if rng.random() < p_bi: bi.append((order[i], order[j]))
    g = ADMG.create(order, di, bi)
    pairs = [(a, b) for a in g.vertices for b in g.vertices
             if a != b and b in g.descendants([a])]
    if not pairs:
        continue
    x, y = pairs[rng.randrange(len(pairs))]
    rows.append(dict(graph=g.to_dict(), x=x, y=y,
                     ananke=id_ananke(g, x, y), y0=id_y0(g, x, y)))

out = Path(__file__).parent / "causaleffect_input.json"
out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
print("wrote", out, len(rows), "instances")
print("consensus non-ID:", sum(1 for r in rows if not r["y0"]))
print("y0/ananke disagreements:", sum(1 for r in rows if r["y0"] != r["ananke"]))
