"""Reason quality on CORRECT refusals: what does a model say when it is right?

A correct refusal is an instance where the query is provably not identifiable and
the model said so. The question is whether the verdict came with an inspectable
justification naming a real obstruction (a bow arc, a hedge, a c-component), or
with nothing at all.

This is descriptive only. The keyword rates below say how often a term APPEARS,
not whether the obstruction cited is the correct one for that graph -- checking
that requires reading the graph, and was done by hand on a handful of cases
(recorded in `hand_checked` below). No correctness rate is claimed or implied.

Patterns are written out in the output so the percentages are reproducible.

Run:  python src/refusal_reasoning.py
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS = ["gemini-3.7-flash", "gemini-3.1-pro-preview", "gpt-5.5-2026-04-23"]

# Raw per-instance records per model. All three ran the SAME prompt on the SAME
# 600-instance main pool, so the comparison is like-for-like; only the filename
# convention differs, because the second vendor was added later.
SOURCES = {
    "gemini-3.7-flash": "06_idbench__gemini-3.7-flash__named.jsonl",
    "gemini-3.1-pro-preview": "06_idbench__gemini-3.1-pro-preview__named.jsonl",
    "gpt-5.5-2026-04-23": "10_vendor2__gpt-5.5-2026-04-23__main__t32768.jsonl",
}

# Obstruction vocabulary. Presence only -- not a correctness judgement.
PATTERNS = {
    "hedge": r"\bhedge",
    "bow_arc": r"bow[-\s]?arc",
    "c_component_or_district": r"c-?component|district",
    "back_door": r"back[-\s]?door",
    "front_door": r"front[-\s]?door",
    "confounding": r"confound",
    "collider": r"collider",
}

# Cases verified BY HAND against the graph. Two of five sampled could be fully
# checked from the reply text; the other three were reasoned but not resolvable
# within the excerpt read. This is a spot check, not an audit.
HAND_CHECKED = [
    {
        "model": "gemini-3.1-pro-preview",
        "query": "P(V5 | do(V0))",
        "n_vertices": 7,
        "n_bidirected": 8,
        "cited": "bow arc",
        "verified": True,
        "note": (
            "V0 -> V5 together with V0 <-> V5 is a bow arc, so the pair {V0,V5} is "
            "a hedge for the query. Obstruction named is correct."
        ),
    },
    {
        "model": "gemini-3.1-pro-preview",
        "query": "P(hepatomegaly | do(Steatosis))",
        "n_vertices": 6,
        "n_bidirected": 2,
        "cited": "hedge",
        "verified": True,
        "note": (
            "{Steatosis, THepatitis, hepatomegaly} is bidirected-connected with each "
            "vertex having at most one child, hence a C-forest rooted at "
            "hepatomegaly; dropping Steatosis leaves a sub-C-forest with the same "
            "root. That is a hedge. Obstruction named is correct."
        ),
    },
]


def analyse(rows: list[dict]) -> dict:
    correct_refusals = [
        r for r in rows
        if r.get("predicted_identifiable") is False and not r["identifiable"]
    ]
    lengths = [len(r.get("response") or "") for r in correct_refusals]
    n = len(correct_refusals)
    cites = {}
    for name, pat in PATTERNS.items():
        hits = sum(
            1 for r in correct_refusals
            if re.search(pat, (r.get("response") or "").lower())
        )
        cites[name] = {"n": hits, "frac": round(hits / n, 4) if n else None}
    any_hit = sum(
        1 for r in correct_refusals
        if any(re.search(p, (r.get("response") or "").lower())
               for p in PATTERNS.values())
    )
    # The mean is misleading on its own: the length distribution is bimodal. A
    # reply of exactly "VERDICT: NOT IDENTIFIABLE" is 25 characters and carries no
    # justification at all, so count those separately rather than letting a long
    # minority pull the mean up and imply the model reasons routinely.
    verdict_only = sum(1 for x in lengths if x <= 30)
    return {
        "n_correct_refusals": n,
        "response_length_chars": {
            "mean": round(statistics.mean(lengths), 1) if lengths else None,
            "median": statistics.median(lengths) if lengths else None,
            "min": min(lengths) if lengths else None,
            "max": max(lengths) if lengths else None,
            "p90": round(statistics.quantiles(lengths, n=10)[8], 1)
            if len(lengths) > 9 else None,
        },
        "verdict_only_no_justification": {
            "n": verdict_only,
            "frac": round(verdict_only / n, 4) if n else None,
            "definition": "reply <= 30 chars, i.e. the VERDICT line and nothing else",
        },
        "cites_any_obstruction_term": {
            "n": any_hit,
            "frac": round(any_hit / n, 4) if n else None,
        },
        "obstruction_terms": cites,
    }


def main() -> None:
    out = {
        "sources": SOURCES,
        "pool": "main pool, 600 instances, identical prompt for all models",
        "definition": (
            "correct refusal = query provably NOT identifiable AND model predicted "
            "not identifiable"
        ),
        "patterns": PATTERNS,
        "caveat": (
            "Keyword rates are PRESENCE of a term, not correctness of the "
            "obstruction cited. No correctness rate is claimed. Hand-verified "
            "cases are listed separately and number two."
        ),
        "by_model": {},
        "hand_checked": HAND_CHECKED,
        "n_hand_checked": len(HAND_CHECKED),
    }
    for m in MODELS:
        p = ROOT / "results" / SOURCES[m]
        rows = [
            json.loads(l)
            for l in p.read_text(encoding="utf-8").splitlines() if l.strip()
        ]
        out["by_model"][m] = analyse(rows)

    dest = ROOT / "results" / "06_refusal_reasoning.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for m in MODELS:
        d = out["by_model"][m]
        print(f"\n{m}")
        print(f"  correct refusals      : {d['n_correct_refusals']}")
        L = d["response_length_chars"]
        print(f"  response length chars : mean {L['mean']}  median {L['median']}  "
              f"p90 {L['p90']}  min {L['min']}  max {L['max']}")
        V = d["verdict_only_no_justification"]
        print(f"  verdict-only (no just): {V['n']} ({V['frac']})")
        print(f"  cites any obstruction : {d['cites_any_obstruction_term']['n']} "
              f"({d['cites_any_obstruction_term']['frac']})")
        for k, v in sorted(d["obstruction_terms"].items(),
                           key=lambda kv: -kv[1]["n"]):
            if v["n"]:
                print(f"     {k:26s} {v['n']:4d}  {v['frac']}")
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
