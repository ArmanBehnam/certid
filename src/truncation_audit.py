"""Truncation and verdict-route audit of the verdict runs, from the verbatim logs.

Why this exists. Two of the verdict result files cannot show, on their own,
which responses were cut off by the output budget:

  * results/06_idbench__<model>__named.jsonl (main pool). The run predates the
    Gemini client recording finish_reason, and the rows carry no token usage.
    The shipped rows show gemini-3.1-pro-preview with 3 failed calls and 8
    responses without a VERDICT line, but not why the 8 have none.
  * results/08_scale__gemini-3.1-pro-preview__verdict__t32768.jsonl (scale
    grid). 599 of its 600 rows were served from the log cache, which at the time
    did not carry finish_reason, so the rows' `truncated` field is None and the
    metrics' truncation_rate reads 0.0 for that model.

The logs (logs/llm/) carry token usage for every call, and finish_reason for
every call made after it was added. For a thinking model the output budget is
shared between thinking and visible text, so a response whose output + thoughts
count sits at the budget ceiling was cut off by the budget. This script joins
every result row to its log record (same prompt bytes, same response text) and
classifies it, then recomputes the shipped metrics as they stand and as they
would be with truncated responses excluded. It changes no shipped file.

Classification of a row that received a response:
  truncated        output + thoughts >= budget - CAP_SLACK, or the log says
                   finish_reason is MAX_TOKENS / length
  format_failure   not truncated, and no verdict could be parsed
  ok               everything else
plus api_error for rows whose call failed.

Verdict route. parse_verdict (run_idbench.py) decides in this order: a window of
120 characters after the first occurrence of "VERDICT" (or the whole text if the
word is absent) is searched for a negated form, then for "IDENTIFIABLE"; failing
both, a response that supplied an estimand block counts as a claim of
identifiability. Every stored verdict is therefore reached by one of three
routes, which this script replays and records per row:
  verdict_line       the word VERDICT is present and the window decided
  whole_text_fallback  VERDICT absent; the keyword search over the whole text decided
  estimand_fallback  neither decided; the estimand block did
The main-pool Gemini runner counts an estimand block only if it parses under the
estimand grammar; the scale-grid and second-vendor runners count any JSON object
in a fenced block. `strict_format_line` additionally records whether the reply
contains a line that is exactly "VERDICT: IDENTIFIABLE" or "VERDICT: NOT
IDENTIFIABLE". Route counts are reported per outcome cell (false claim, correct
refusal, correct claim, miss), overall and per size on the scale grid.

Run:    python src/truncation_audit.py
Writes: results/13_truncation_audit.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from estimand_dsl import DSLParseError, extract_json_block, parse  # noqa: E402
from graphs import ADMG  # noqa: E402
from idbench import serialise as serialise_multiline  # noqa: E402
from run_idbench import PROMPT, parse_verdict  # noqa: E402
from run_repair import serialise as serialise_compact  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "13_truncation_audit.json"
CAP_SLACK = 8   # the observed Gemini ceiling sits 4 tokens under the budget
STRICT = re.compile(r"^\s*VERDICT:\s*(NOT IDENTIFIABLE|IDENTIFIABLE)\s*$", re.IGNORECASE | re.MULTILINE)
NEGATED = ("NOT IDENTIFIABLE", "NON-IDENTIFIABLE", "NOT-IDENTIFIABLE", "UNIDENTIFIABLE")
CELLS = ("false_claim", "correct_refusal", "correct_claim", "miss")
ROUTES = ("verdict_line", "estimand_fallback", "whole_text_fallback")

RUNS = [
    dict(run="main_pool", model="gemini-3.7-flash", budget=16384, serialise="multiline", fallback="dsl",
         rows="results/06_idbench__gemini-3.7-flash__named.jsonl",
         log="logs/llm/idbench_named__gemini-3.7-flash.jsonl",
         metrics="results/06_idbench_metrics__gemini-3.7-flash__named.json", key="instance_id"),
    dict(run="main_pool", model="gemini-3.1-pro-preview", budget=16384, serialise="multiline", fallback="dsl",
         rows="results/06_idbench__gemini-3.1-pro-preview__named.jsonl",
         log="logs/llm/idbench_named__gemini-3.1-pro-preview.jsonl",
         metrics="results/06_idbench_metrics__gemini-3.1-pro-preview__named.json", key="instance_id"),
    dict(run="main_pool", model="gpt-5.5-2026-04-23", budget=32768, serialise="compact", fallback="any_json",
         rows="results/10_vendor2__gpt-5.5-2026-04-23__main__t32768.jsonl",
         log="logs/llm/vendor2_main__gpt-5.5-2026-04-23.jsonl",
         metrics="results/10_vendor2_metrics__gpt-5.5-2026-04-23__main__t32768.json", key="instance_id"),
    dict(run="scale_grid", model="gemini-3.7-flash", budget=32768, serialise="compact", fallback="any_json",
         rows="results/08_scale__gemini-3.7-flash__verdict__t32768.jsonl",
         log="logs/llm/scale_verdict_t32768__gemini-3.7-flash.jsonl",
         metrics="results/08_scale_metrics__gemini-3.7-flash__verdict__t32768.json", key="instance_index"),
    dict(run="scale_grid", model="gemini-3.1-pro-preview", budget=32768, serialise="compact", fallback="any_json",
         rows="results/08_scale__gemini-3.1-pro-preview__verdict__t32768.jsonl",
         log="logs/llm/scale_verdict_t32768__gemini-3.1-pro-preview.jsonl",
         metrics="results/08_scale_metrics__gemini-3.1-pro-preview__verdict__t32768.json", key="instance_index"),
    dict(run="scale_grid", model="gpt-5.5-2026-04-23", budget=32768, serialise="compact", fallback="any_json",
         rows="results/10_vendor2__gpt-5.5-2026-04-23__scale__t32768.jsonl",
         log="logs/llm/vendor2_scale__gpt-5.5-2026-04-23.jsonl",
         metrics="results/10_vendor2_metrics__gpt-5.5-2026-04-23__scale__t32768.json", key="instance_index"),
]

# Runs whose logs carry finish_reason for every call: a plain count is enough.
OTHER_LOGS = [
    "logs/llm/repeat_s3__gemini-3.7-flash.jsonl",
    "logs/llm/repeat_s3__gemini-3.1-pro-preview.jsonl",
    "logs/llm/justify__gemini-3.7-flash.jsonl",
    "logs/llm/justify__gemini-3.1-pro-preview.jsonl",
    "logs/llm/justify__gpt-5.5-2026-04-23.jsonl",
]


def load_jsonl(rel: str) -> list[dict]:
    return [json.loads(l) for l in (ROOT / rel).read_text(encoding="utf-8").splitlines() if l.strip()]


def total_tokens(rec: dict) -> int | None:
    """Visible plus reasoning tokens. Gemini logs them separately; the OpenAI
    output count already includes reasoning."""
    u = rec.get("usage")
    if not u:
        return None
    if "reasoning_tokens" in u:
        return u.get("output_tokens") or 0
    return (u.get("output_tokens") or 0) + (u.get("thoughts_tokens") or 0)


def has_estimand(text: str, vertices: list[str], fallback: str) -> bool:
    blob = extract_json_block(text)
    if blob is None:
        return False
    if fallback == "dsl":                       # run_idbench: a grammar-valid estimand
        try:
            parse(blob, vertices)
            return True
        except DSLParseError:
            return False
    return isinstance(blob, dict)               # run_scale, run_vendor2: any JSON object


def route_of(text: str, has_est: bool):
    """Replay parse_verdict's branches and name the one that decided."""
    up = text.upper()
    idx = up.find("VERDICT")
    window = up[idx:idx + 120] if idx >= 0 else up
    if any(n in window for n in NEGATED) or "IDENTIFIABLE" in window:
        return "verdict_line" if idx >= 0 else "whole_text_fallback"
    if has_est:
        return "estimand_fallback"
    return "none"


def strict_line(text: str):
    m = STRICT.search(text)
    if not m:
        return None
    return m.group(1).upper() != "NOT IDENTIFIABLE"


def cell_of(pred, label) -> str:
    if pred and not label:
        return "false_claim"
    if not pred and not label:
        return "correct_refusal"
    if pred and label:
        return "correct_claim"
    return "miss"


def route_split(entries: list[dict]) -> dict:
    """Per outcome cell: total, count by route, and count with a strict-format line."""
    out = {}
    for c in CELLS:
        es = [e for e in entries if e.get("cell") == c]
        out[c] = dict(total=len(es),
                      **{r: sum(1 for e in es if e["route"] == r) for r in ROUTES},
                      strict_format_line=sum(1 for e in es if e["strict_format_line"]))
    return out


def metrics_from(rows: list[dict], exclude: set) -> dict:
    """The runners' metric definitions, recomputed from rows. `exclude` removes rows
    from scoring altogether (the truncation-excluded variant)."""
    scored = [r for r in rows if r.get("api_ok") and r.get("predicted_identifiable") is not None
              and r["_key"] not in exclude]
    tp = sum(1 for r in scored if r["predicted_identifiable"] and r["identifiable"])
    tn = sum(1 for r in scored if not r["predicted_identifiable"] and not r["identifiable"])
    fp = sum(1 for r in scored if r["predicted_identifiable"] and not r["identifiable"])
    fn = sum(1 for r in scored if not r["predicted_identifiable"] and r["identifiable"])
    return dict(n_scored=len(scored), tp=tp, tn=tn, fp=fp, fn=fn,
                accuracy=round((tp + tn) / len(scored), 4) if scored else None,
                false_claim_rate=round(fp / (tn + fp), 4) if tn + fp else None,
                false_claim_n=f"{fp}/{tn + fp}",
                miss_rate=round(fn / (tp + fn), 4) if tp + fn else None)


def audit(spec: dict) -> dict:
    rows = load_jsonl(spec["rows"])
    logs = load_jsonl(spec["log"])
    ser = serialise_multiline if spec["serialise"] == "multiline" else serialise_compact
    by_sha: dict[str, list[dict]] = {}
    for r in logs:
        by_sha.setdefault(r["prompt_sha"], []).append(r)
    cap = spec["budget"] - CAP_SLACK
    totals_all = [t for t in (total_tokens(r) for r in logs if r.get("ok")) if t is not None]
    log_truncated_flags = sum(1 for r in logs if r.get("ok") and r.get("truncated"))

    per_row, mismatches = [], []
    for row in rows:
        key = row[spec["key"]]
        row["_key"] = key
        g = ADMG.from_dict(row["graph"])
        prompt = PROMPT.format(graph=ser(g, row["x"], row["y"]), x=row["x"], y=row["y"])
        sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        e = dict(key=key, n_vertices=row["n_vertices"], label=row["identifiable"], prompt_sha=sha)
        if not row.get("api_ok"):
            e.update(category="api_error", api_error=row.get("api_error"), counted_as="api_error")
            per_row.append(e)
            continue
        text = row["response"]
        matches = [r for r in by_sha.get(sha, []) if r.get("ok") and r.get("text") == text]
        totals = [t for t in (total_tokens(r) for r in matches) if t is not None]
        finishes = sorted({str(r.get("finish_reason")) for r in matches})
        has_est = has_estimand(text, list(g.vertices), spec["fallback"])
        verdict = parse_verdict(text, has_estimand=has_est)
        if verdict != row.get("predicted_identifiable"):
            mismatches.append(key)
        pred = row.get("predicted_identifiable")
        route = route_of(text, has_est) if pred is not None else "none"
        counted = "unparseable" if pred is None else cell_of(pred, row["identifiable"])
        at_cap = (bool(totals) and max(totals) >= cap) or bool({"MAX_TOKENS", "length"} & set(finishes))
        e.update(n_matching_log_records=len(matches),
                 output_plus_thoughts=max(totals) if totals else None,
                 finish_reason_in_log=finishes if finishes and finishes != ["None"] else None,
                 finish_reason_in_row=row.get("finish_reason"),
                 verdict_line_present="VERDICT" in text.upper(),
                 strict_format_line=strict_line(text) is not None,
                 route=route, predicted=pred, counted_as=counted,
                 cell=counted if pred is not None else None,
                 response_chars=len(text))
        if not matches:
            e["category"] = "unmatched"
        elif at_cap:
            e["category"] = "truncated"
            e["response_tail"] = text[-60:]
        elif pred is None:
            e["category"] = "format_failure"
            e["response_tail"] = text[-60:]
        else:
            e["category"] = "ok"
        per_row.append(e)

    truncated = [e for e in per_row if e["category"] == "truncated"]
    exclude = {e["key"] for e in truncated}
    counts = Counter(e["category"] for e in per_row)
    out = dict(
        run=spec["run"], model=spec["model"], budget=spec["budget"], cap_threshold=cap,
        result_file=spec["rows"], log_file=spec["log"], metrics_file=spec["metrics"],
        estimand_fallback_rule=("grammar-valid estimand block" if spec["fallback"] == "dsl"
                                else "any JSON object in a fenced block"),
        n_result_rows=len(rows), n_log_records=len(logs),
        observed_max_output_plus_thoughts_in_log=max(totals_all) if totals_all else None,
        log_records_with_truncated_flag=log_truncated_flags,
        rows_with_finish_reason_field=sum(1 for r in rows if r.get("finish_reason") is not None),
        verdict_rederivation_mismatches=mismatches,
        counts=dict(counts),
        truncated_by_outcome=dict(Counter(f"{e['route']}/{e['counted_as']}" for e in truncated)),
        truncated_keys=[e["key"] for e in truncated],
        format_failure_keys=[e["key"] for e in per_row if e["category"] == "format_failure"],
        api_error_keys=[e["key"] for e in per_row if e["category"] == "api_error"],
        whole_text_fallback_keys=[e["key"] for e in per_row if e.get("route") == "whole_text_fallback"],
        estimand_fallback_keys=[e["key"] for e in per_row if e.get("route") == "estimand_fallback"],
        route_split=route_split(per_row),
        route_split_keys={c: {r: [e["key"] for e in per_row if e.get("cell") == c and e["route"] == r]
                              for r in ROUTES if r != "verdict_line"} for c in CELLS},
        metrics_as_shipped=metrics_from(rows, set()),
        metrics_truncated_excluded=metrics_from(rows, exclude),
        rows_not_ok=[e for e in per_row if e["category"] != "ok"],
    )
    if spec["run"] == "scale_grid":
        by_size = {}
        for n in sorted({r["n_vertices"] for r in rows}):
            rs = [r for r in rows if r["n_vertices"] == n]
            es = [e for e in per_row if e["n_vertices"] == n]
            ex = {e["key"] for e in truncated if e["n_vertices"] == n}
            by_size[n] = dict(n=len(rs), truncated=len(ex),
                              truncation_rate=round(len(ex) / len(rs), 4),
                              route_split=route_split(es),
                              metrics_as_shipped=metrics_from(rs, set()),
                              metrics_truncated_excluded=metrics_from(rs, ex))
        out["by_size"] = by_size
    # cross-check against the shipped metrics file
    m = json.loads((ROOT / spec["metrics"]).read_text(encoding="utf-8"))
    shipped = m.get("overall", m)
    out["shipped_metrics_reproduced"] = dict(
        accuracy=(shipped.get("accuracy"), out["metrics_as_shipped"]["accuracy"]),
        false_claim_rate=(shipped.get("false_claim_rate"), out["metrics_as_shipped"]["false_claim_rate"]),
        equal=bool(abs((shipped.get("accuracy") or 0) - out["metrics_as_shipped"]["accuracy"]) < 1e-9
                   and abs((shipped.get("false_claim_rate") or 0) - out["metrics_as_shipped"]["false_claim_rate"]) < 1e-9),
    )
    return out


def other_logs() -> list[dict]:
    res = []
    for rel in OTHER_LOGS:
        rs = load_jsonl(rel)
        ok = [r for r in rs if r.get("ok")]
        res.append(dict(log=rel, ok_records=len(ok),
                        finish_reason_present=sum(1 for r in ok if r.get("finish_reason") is not None),
                        truncated=sum(1 for r in ok if r.get("truncated")),
                        max_output_plus_thoughts=max((t for t in (total_tokens(r) for r in ok) if t is not None), default=None)))
    return res


def main() -> None:
    report = dict(
        purpose="which verdict responses were cut off by the output budget, by which route each "
                "stored verdict was parsed, and the shipped metrics reproduced as they stand and "
                "recomputed with truncated responses excluded; derived from the verbatim call logs",
        cap_slack=CAP_SLACK,
        routes=dict(verdict_line="the word VERDICT is present and the 120-character window after it decided",
                    whole_text_fallback="VERDICT absent; the keyword search over the whole text decided",
                    estimand_fallback="neither decided; an estimand block counted as a claim of identifiability"),
        runs=[audit(s) for s in RUNS],
        other_logs=other_logs(),
    )
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for a in report["runs"]:
        print(f"{a['run']} / {a['model']}: budget {a['budget']}, max tokens in log "
              f"{a['observed_max_output_plus_thoughts_in_log']}, counts {a['counts']}")
        print(f"   truncated by route/outcome: {a['truncated_by_outcome']}")
        print(f"   metrics as shipped     : {a['metrics_as_shipped']}  (reproduces shipped file: {a['shipped_metrics_reproduced']['equal']})")
        print(f"   truncated excluded     : {a['metrics_truncated_excluded']}")
        for c in CELLS:
            print(f"   route split {c:16s}: {a['route_split'][c]}")
        if a["verdict_rederivation_mismatches"]:
            print(f"   VERDICT RE-DERIVATION MISMATCHES: {a['verdict_rederivation_mismatches']}")
        if "by_size" in a:
            print("   by size, truncated:", {n: v["truncated"] for n, v in a["by_size"].items()})
            print("   by size, false claims by route:",
                  {n: {k: v["route_split"]["false_claim"][k] for k in ("total",) + ROUTES}
                   for n, v in a["by_size"].items()})
    for o in report["other_logs"]:
        print(f"{o['log']}: ok {o['ok_records']}, finish_reason present {o['finish_reason_present']}, truncated {o['truncated']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
