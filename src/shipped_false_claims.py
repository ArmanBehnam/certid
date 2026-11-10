"""False claims of the shipped runs, in the format of results/rebuttal/false_claims.jsonl.

Main pool and original scale grid, for gemini-3.7-flash, gemini-3.1-pro-preview
and gpt-5.5-2026-04-23. A false claim is an identifiable verdict on a
non-identifiable instance, as stored in the shipped results. The estimand is
extracted from the stored response and parsed with the current DSL code, the
same way run_models scores a response, since only some shipped runs store a
parsed estimand.

Run:
    python src/shipped_false_claims.py [--out results/rebuttal/false_claims_shipped.jsonl]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from estimand_dsl import DSLParseError, extract_json_block, parse  # noqa: E402
from graphs import ADMG  # noqa: E402
from run_models import verdict_route  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RUNS = [
    ("gemini-3.7-flash", "main", RES / "06_idbench__gemini-3.7-flash__named.jsonl"),
    ("gemini-3.1-pro-preview", "main", RES / "06_idbench__gemini-3.1-pro-preview__named.jsonl"),
    ("gpt-5.5-2026-04-23", "main", RES / "10_vendor2__gpt-5.5-2026-04-23__main__t32768.jsonl"),
    ("gemini-3.7-flash", "scale", RES / "08_scale__gemini-3.7-flash__verdict__t32768.jsonl"),
    ("gemini-3.1-pro-preview", "scale", RES / "08_scale__gemini-3.1-pro-preview__verdict__t32768.jsonl"),
    ("gpt-5.5-2026-04-23", "scale", RES / "10_vendor2__gpt-5.5-2026-04-23__scale__t32768.jsonl"),
]


def as_list(v) -> list[str]:
    return list(v) if isinstance(v, (list, tuple)) else [v]


def claims(model: str, run: str, path: Path) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    complete = all(r.get("api_ok", True) for r in rows)
    out = []
    for r in rows:
        if r["identifiable"] or not r.get("predicted_identifiable"):
            continue
        text = r.get("response") or ""
        blob = extract_json_block(text)
        node = None
        if isinstance(blob, dict):
            try:
                node = parse(blob, list(ADMG.from_dict(r["graph"]).vertices))
            except DSLParseError:
                node = None
        g = r["graph"]
        out.append(dict(
            model=model, run=run, run_complete=complete,
            instance_id=str(r.get("instance_id", r.get("instance_index"))),
            n=r["n_vertices"], x=as_list(r["x"]), y=as_list(r["y"]),
            graph=dict(vertices=g["vertices"], directed=g["directed"], bidirected=g["bidirected"]),
            estimand=node, route=verdict_route(text, isinstance(blob, dict))[1],
        ))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "rebuttal" / "false_claims_shipped.jsonl"))
    a = ap.parse_args()
    rows = [c for model, run, path in RUNS for c in claims(model, run, path)]
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        for c in rows:
            fh.write(json.dumps(c) + "\n")
    print(len(rows), dict(collections.Counter((c["model"], c["run"]) for c in rows)))
    print("no estimand:", sum(c["estimand"] is None for c in rows),
          "routes:", dict(collections.Counter(c["route"] for c in rows)))


if __name__ == "__main__":
    main()
