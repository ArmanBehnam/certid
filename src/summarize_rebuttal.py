"""Combined summary of the rebuttal runs: results/rebuttal/summary.json and .md.

For every scored run: accuracy, false-claim rate on non-identifiable instances
and miss rate on identifiable ones, each with a 95% Wilson interval and raw
counts; truncations, parse failures and parse routes; a two-sided Fisher exact
test of the false-claim rate against gpt-5.5 on the same instance set. On the
grids, the false-claim rate by n and by |An(Y)| bucket, and on the hard grid by
query shape. Both estimand checks, with refuted ids and skip reasons. Errors
are split into false claims and misses.

Also writes results/rebuttal/false_claims.jsonl, one line per false claim (an
identifiable verdict on a non-identifiable instance) in every scored run, with
the graph, the query, the parsed estimand and the parse route. The file is
rebuilt from the scored runs each time, so it grows as runs finish.

Rates are over responses with a parsed verdict, as in run_vendor2; responses
without one are counted separately. On the main pool the gpt-5.5 reference is
the shipped run at a 32,768-token budget.

Run:
    python src/summarize_rebuttal.py
"""

from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from graphs import ADMG  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "rebuttal"
GPT55 = "gpt-5.5-2026-04-23"
OR_PIN = {
    "openai/gpt-oss-120b": "__deepinfra_bf16",
    "openai/gpt-oss-20b": "__deepinfra_bf16",
    "qwen/qwen3.8-27b": "__deepinfra_bf16",
    "deepseek/deepseek-r1-0528": "__siliconflow_fp8",
    "anthropic/claude-opus-5.5": "__anthropic",
}
SETS = {"R1": ("scale_fresh", "default"), "R2": ("scale_fresh", "procedural"),
        "R3": ("hard", "default"), "R4": ("nl", "nl"), "R5": ("main", "default"),
        "R6": ("scale_fresh", "default")}
SIZE = {"scale_fresh": 600, "hard": 400, "nl": 240, "main": 600}
PLAN = {
    "R1": [GPT55, "gpt-6.1-sol", "gemini-3.1-pro-preview", "gemini-3.8-flash"],
    "R2": [GPT55, "gemini-3.1-pro-preview", "gemini-3.8-flash"],
    "R3": [GPT55, "gpt-6.1-sol", "gemini-3.1-pro-preview", "gemini-3.8-flash"],
    "R4": [GPT55, "gemini-3.1-pro-preview", "gemini-3.8-flash"],
    "R5": ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "deepseek/deepseek-r1-0528",
           "anthropic/claude-opus-5.5", "gpt-6.1-sol", "gemini-3.8-flash"],
    "R6": ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "anthropic/claude-opus-5.5"],
}
SHIPPED_MAIN = ROOT / "results" / "10_vendor2__gpt-5.5-2026-04-23__main__t32768.jsonl"


def jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def slug(model: str, pool: str, variant: str) -> str:
    return f"{model.replace('/', '_')}__{pool}__{variant}__t65536{OR_PIN.get(model, '')}"


def wilson(k: int, n: int, z: float = 1.959964) -> list | None:
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def rate(k: int, n: int) -> dict:
    return dict(k=k, n=n, rate=round(k / n, 4) if n else None, ci95=wilson(k, n))


def as_list(v) -> list[str]:
    return v if isinstance(v, list) else [v]


def anc_size(r: dict) -> int:
    return len(ADMG.from_dict(r["graph"]).ancestors(as_list(r["y"])))


def anc_bucket(k: int) -> str:
    return "<15" if k < 15 else ("15-24" if k < 25 else ">=25")


def decisions(rows: list[dict]) -> dict:
    scored = [r for r in rows if r.get("predicted_identifiable") is not None]
    nonid = [r for r in scored if not r["identifiable"]]
    ident = [r for r in scored if r["identifiable"]]
    fc = sum(bool(r["predicted_identifiable"]) for r in nonid)
    miss = sum(not r["predicted_identifiable"] for r in ident)
    return dict(
        sent=len(rows), scored=len(scored),
        accuracy=rate(sum(r["predicted_identifiable"] == r["identifiable"] for r in scored),
                      len(scored)),
        false_claim=rate(fc, len(nonid)),
        miss=rate(miss, len(ident)),
        errors=dict(total=fc + miss, false_claims=fc, misses=miss,
                    false_claim_share=round(fc / (fc + miss), 4) if fc + miss else None),
    )


def fisher(a: dict, b: dict) -> float | None:
    from scipy.stats import fisher_exact

    if not a["n"] or not b["n"]:
        return None
    table = [[a["k"], a["n"] - a["k"]], [b["k"], b["n"] - b["k"]]]
    return float(fisher_exact(table, alternative="two-sided")[1])


def estimands(rows: list[dict]) -> dict:
    tp = [r for r in rows if r["identifiable"] and r.get("predicted_identifiable")]
    out = dict(true_positives=len(tp),
               parse_failures=sum(1 for r in tp if r.get("estimand_parse_error")))
    for label, field in (("orig", "estimand_check"), ("ext", "estimand_check_ext")):
        checked = [r for r in tp if (r.get(field) or {}).get("checked")]
        out[label] = dict(
            checked=len(checked),
            correct=sum(1 for r in checked if r[field]["correct"]),
            refuted=[dict(id=str(r.get("instance_id", r.get("instance_index"))),
                          max_abs_diff=r[field]["max_abs_diff"],
                          max_nonoutcome_spread=r[field]["max_nonoutcome_spread"])
                     for r in checked if not r[field]["correct"]],
            skipped=collections.Counter(
                (r.get(field) or {}).get("reason", "no estimand")
                for r in tp if not (r.get(field) or {}).get("checked")).most_common(),
        )
    return out


def breakdown(rows: list[dict], key) -> dict:
    groups = collections.defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return {str(k): decisions(v)["false_claim"] for k, v in sorted(groups.items())}


def summarise(tag: str, model: str, rows: list[dict], ref_rows: list[dict] | None,
              ref_name: str | None) -> dict:
    pool = SETS[tag][0]
    d = decisions(rows)
    s = dict(
        run=tag, model=model, pool=pool, variant=SETS[tag][1],
        complete=len(rows) == SIZE[pool] and all(r.get("api_ok") for r in rows),
        **d,
        unparsed_verdict=sum(1 for r in rows if r.get("api_ok") and r.get("predicted_identifiable") is None),
        api_errors=sum(1 for r in rows if not r.get("api_ok")),
        truncated=sum(1 for r in rows if r.get("truncated")),
        routes=dict(collections.Counter(str(r.get("verdict_route")) for r in rows)),
        estimand=estimands(rows),
    )
    if ref_rows is not None:
        ref = decisions(ref_rows)["false_claim"]
        s["fisher_vs_gpt55"] = dict(reference=ref_name, reference_false_claim=ref,
                                    p_two_sided=fisher(d["false_claim"], ref))
    if pool in ("scale_fresh", "hard"):
        nkey = (lambda r: r["size_cell"]) if pool == "scale_fresh" else (lambda r: r["n_cell"])
        s["false_claim_by_n"] = breakdown(rows, nkey)
        s["false_claim_by_anc"] = breakdown(rows, lambda r: anc_bucket(anc_size(r)))
    if pool == "hard":
        s["false_claim_by_shape"] = breakdown(rows, lambda r: r["cell"])
    if pool in ("main", "nl"):
        s["false_claim_by_family"] = breakdown(rows, lambda r: r["family"])
    return s


def load(model: str, tag: str) -> list[dict] | None:
    pool, variant = SETS[tag]
    p = OUT / f"{slug(model, pool, variant)}.jsonl"
    return jsonl(p) if p.exists() else None


def reference(tag: str):
    if tag == "R5":
        return jsonl(SHIPPED_MAIN), "gpt-5.5, shipped main-pool run, 32,768 tokens"
    ref_tag = "R1" if tag == "R6" else tag
    rows = load(GPT55, ref_tag)
    return rows, f"gpt-5.5, {ref_tag}" if rows is not None else None


def fmt_rate(x: dict) -> str:
    if not x["n"]:
        return "-"
    lo, hi = x["ci95"]
    return f"{x['k']}/{x['n']} = {x['rate']:.3f} [{lo:.3f}, {hi:.3f}]"


def markdown(runs: list[dict], pending: list[str]) -> str:
    lines = ["# Rebuttal runs: summary", "",
             "Rates are over responses with a parsed verdict; brackets are 95% Wilson intervals. "
             "Fisher p is two-sided, false-claim rate against gpt-5.5 on the same instances "
             "(main pool: the shipped 32,768-token run).", "",
             "| run | model | set | complete | accuracy | false claims | misses | errors (false-claim share) | trunc | unparsed | Fisher p |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in runs:
        f = s.get("fisher_vs_gpt55") or {}
        p = f.get("p_two_sided")
        e = s["errors"]
        share = "-" if e["false_claim_share"] is None else f"{e['false_claim_share']:.2f}"
        lines.append(
            f"| {s['run']} | {s['model']} | {s['pool']}/{s['variant']} | "
            f"{'yes' if s['complete'] else 'no'} | {fmt_rate(s['accuracy'])} | "
            f"{fmt_rate(s['false_claim'])} | {fmt_rate(s['miss'])} | {e['total']} ({share}) | "
            f"{s['truncated']} | {s['unparsed_verdict']} | {'-' if p is None else f'{p:.3g}'} |")
    lines += ["", "## Estimands", "",
              "| run | model | true positives | parse failures | orig correct/checked | ext correct/checked | ext refuted (max abs diff) |",
              "|---|---|---|---|---|---|---|"]
    for s in runs:
        e = s["estimand"]
        worst = sorted(e["ext"]["refuted"], key=lambda x: -x["max_abs_diff"])[:3]
        ref = (f"{len(e['ext']['refuted'])}; worst " +
               ", ".join(f"{x['id']} ({x['max_abs_diff']:.1e})" for x in worst)) if worst else "-"
        lines.append(f"| {s['run']} | {s['model']} | {e['true_positives']} | {e['parse_failures']} | "
                     f"{e['orig']['correct']}/{e['orig']['checked']} | "
                     f"{e['ext']['correct']}/{e['ext']['checked']} | {ref} |")
    for key, title in (("false_claim_by_n", "False-claim rate by n"),
                       ("false_claim_by_anc", "False-claim rate by |An(Y)|"),
                       ("false_claim_by_shape", "False-claim rate by |X|x|Y| (hard grid)"),
                       ("false_claim_by_family", "False-claim rate by family")):
        rel = [s for s in runs if key in s]
        if not rel:
            continue
        cols = sorted({c for s in rel for c in s[key]},
                      key=lambda c: (["<15", "15-24", ">=25"].index(c), c)
                      if c in ("<15", "15-24", ">=25") else (len(c), c))
        lines += ["", f"## {title}", "", "| run | model | " + " | ".join(cols) + " |",
                  "|---|---|" + "---|" * len(cols)]
        for s in rel:
            cells = [fmt_rate(s[key][c]) if c in s[key] else "-" for c in cols]
            lines.append(f"| {s['run']} | {s['model']} | " + " | ".join(cells) + " |")
    def grouped(skipped):
        c = collections.Counter()
        for reason, n in skipped:
            c[reason.split(":")[0].split(",")[0]] += n
        return ", ".join(f"{k} {v}" for k, v in c.most_common()) or "none"

    lines += ["", "## Routes and estimand skips", "",
              "Skip reasons are grouped; summary.json lists each one.", ""]
    for s in runs:
        e = s["estimand"]
        routes = ", ".join(f"{k} {v}" for k, v in s["routes"].items())
        lines.append(f"- {s['run']} {s['model']}: routes {routes}; orig skipped: "
                     f"{grouped(e['orig']['skipped'])}; ext skipped: {grouped(e['ext']['skipped'])}")
    if pending:
        lines += ["", "## Not yet scored", ""] + [f"- {p}" for p in pending]
    return "\n".join(lines) + "\n"


def false_claims(tag: str, model: str, rows: list[dict], complete: bool) -> list[dict]:
    out = []
    for r in rows:
        if r["identifiable"] or not r.get("predicted_identifiable"):
            continue
        g = r["graph"]
        out.append(dict(
            model=model, run=tag, run_complete=complete,
            instance_id=str(r.get("instance_id", r.get("instance_index"))),
            n=r["n_vertices"], x=as_list(r["x"]), y=as_list(r["y"]),
            graph=dict(vertices=g["vertices"], directed=g["directed"], bidirected=g["bidirected"]),
            estimand=r.get("estimand_node"), route=r.get("verdict_route"),
        ))
    return out


def main() -> None:
    runs, pending, claims = [], [], []
    for tag, models in PLAN.items():
        ref_rows, ref_name = reference(tag)
        for model in models:
            rows = load(model, tag)
            if rows is None:
                pending.append(f"{tag} {model}")
                continue
            use_ref = model != GPT55 and ref_rows is not None
            runs.append(summarise(tag, model, rows, ref_rows if use_ref else None,
                                  ref_name if use_ref else None))
            claims += false_claims(tag, model, rows, runs[-1]["complete"])
    with (OUT / "false_claims.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for c in claims:
            fh.write(json.dumps(c) + "\n")
    (OUT / "summary.json").write_text(json.dumps(dict(runs=runs, pending=pending), indent=2),
                                      encoding="utf-8")
    (OUT / "summary.md").write_text(markdown(runs, pending), encoding="utf-8")
    print(f"summarised {len(runs)} runs; pending {len(pending)}; false claims {len(claims)}")


if __name__ == "__main__":
    main()
