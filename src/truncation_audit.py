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

# The justification-prompt variant: the 300 non-identifiable main-pool instances,
# JUSTIFY_PROMPT, compact serialisation, any-JSON estimand rule (run_justify.py).
JUSTIFY_RUNS = [
    dict(run="justification", model=m, budget=32768, fallback="any_json",
         rows=f"results/11_justify__{m}.jsonl", log=f"logs/llm/justify__{m}.jsonl",
         metrics="results/11_justify_prompt.json", key="instance_id")
    for m in ("gemini-3.7-flash", "gemini-3.1-pro-preview", "gpt-5.5-2026-04-23")
]

# Designed repeat sampling: 200 main-pool instances, 3 fresh samples each, the
# verdict PROMPT with compact serialisation, any-JSON estimand rule
# (run_repeat.py). The rows keep no response text, only its length, verdict and
# finish reason, so each sample is joined to its log record on those.
REPEAT_RUNS = [
    dict(run="repeat_sampling", model=m, budget=32768, fallback="any_json",
         rows=f"results/09_repeat__{m}.jsonl", log=f"logs/llm/repeat_s3__{m}.jsonl",
         metrics="results/09_repeat_sampling.json", key="instance_id")
    for m in ("gemini-3.7-flash", "gemini-3.1-pro-preview")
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


def audit_justify(spec: dict) -> dict:
    """Route split for the justification-prompt variant (rows carry the text)."""
    from run_justify import JUSTIFY_PROMPT

    rows = load_jsonl(spec["rows"])
    logs = load_jsonl(spec["log"])
    by_sha: dict[str, list[dict]] = {}
    for r in logs:
        by_sha.setdefault(r["prompt_sha"], []).append(r)
    ok_logs = [r for r in logs if r.get("ok")]
    entries, mismatches, truncated = [], [], []
    for row in rows:
        key = row[spec["key"]]
        g = ADMG.from_dict(row["graph"])
        prompt = JUSTIFY_PROMPT.format(graph=serialise_compact(g, row["x"], row["y"]), x=row["x"], y=row["y"])
        sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        e = dict(key=key, label=row["identifiable"], prompt_sha=sha)
        if not row.get("api_ok"):
            e.update(category="api_error", counted_as="api_error")
            entries.append(e)
            continue
        text = row["response"]
        has_est = has_estimand(text, list(g.vertices), spec["fallback"])
        if parse_verdict(text, has_estimand=has_est) != row.get("predicted_identifiable"):
            mismatches.append(key)
        pred = row.get("predicted_identifiable")
        matches = [r for r in by_sha.get(sha, []) if r.get("ok") and r.get("text") == text]
        finishes = sorted({str(r.get("finish_reason")) for r in matches})
        e.update(route=route_of(text, has_est) if pred is not None else "none",
                 predicted=pred, counted_as="unparseable" if pred is None else cell_of(pred, row["identifiable"]),
                 cell=None if pred is None else cell_of(pred, row["identifiable"]),
                 strict_format_line=strict_line(text) is not None,
                 n_matching_log_records=len(matches),
                 finish_reason_in_log=finishes if finishes and finishes != ["None"] else None,
                 response_chars=len(text), has_json_block=extract_json_block(text) is not None)
        if "MAX_TOKENS" in finishes or "length" in finishes:
            truncated.append(key)
        entries.append(e)
    m = json.loads((ROOT / spec["metrics"]).read_text(encoding="utf-8"))
    shipped = m["models"][spec["model"]]["justification_prompt"]["verdict"]
    fp = sum(1 for e in entries if e.get("cell") == "false_claim")
    return dict(
        run=spec["run"], model=spec["model"], budget=spec["budget"],
        result_file=spec["rows"], log_file=spec["log"], metrics_file=spec["metrics"],
        estimand_fallback_rule="any JSON object in a fenced block",
        n_result_rows=len(rows), n_log_records=len(logs),
        observed_max_output_plus_thoughts_in_log=max(t for t in (total_tokens(r) for r in ok_logs) if t is not None),
        log_records_with_truncated_flag=sum(1 for r in ok_logs if r.get("truncated")),
        truncated_keys=truncated,
        verdict_rederivation_mismatches=mismatches,
        responses_with_a_json_block=sum(1 for e in entries if e.get("has_json_block")),
        route_split=route_split(entries),
        route_split_keys={c: {r: [e["key"] for e in entries if e.get("cell") == c and e["route"] == r]
                              for r in ROUTES if r != "verdict_line"} for c in CELLS},
        false_claim_keys=[e["key"] for e in entries if e.get("cell") == "false_claim"],
        shipped_false_claim_n=shipped["false_claim_n"],
        shipped_metrics_reproduced=(shipped["false_claim_n"] == f"{fp}/{sum(1 for e in entries if e.get('cell'))}"),
    )


def audit_repeat(spec: dict) -> dict:
    """Route of every sample of the repeat-sampling study, and whether a
    non-unanimous instance involves a change of route rather than a stated verdict."""
    rows = load_jsonl(spec["rows"])
    logs = load_jsonl(spec["log"])
    by_sha: dict[str, list[dict]] = {}
    for r in logs:
        if r.get("ok"):
            by_sha.setdefault(r["prompt_sha"], []).append(r)
    instances, sample_entries, ambiguous, unmatched = [], [], [], []
    for row in rows:
        key = row[spec["key"]]
        g = ADMG.from_dict(row["graph"])
        verts = list(g.vertices)
        prompt = PROMPT.format(graph=serialise_compact(g, row["x"], row["y"]), x=row["x"], y=row["y"])
        sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        # every ok log record for this prompt, with its re-derived verdict and route
        cands = []
        for r in by_sha.get(sha, []):
            text = r["text"]
            has_est = has_estimand(text, verts, spec["fallback"])
            cands.append(dict(text_len=len(text), finish=r.get("finish_reason"),
                              verdict=parse_verdict(text, has_estimand=has_est),
                              route=route_of(text, has_est), strict=strict_line(text) is not None,
                              tokens=total_tokens(r)))
        samples = []
        for s in row["samples"]:
            e = dict(key=key, sample=s["sample"], label=row["identifiable"], predicted=s["predicted_identifiable"])
            if not s.get("api_ok"):
                e.update(route="api_error", cell=None)
                samples.append(e)
                continue
            match = [c for c in cands if c["text_len"] == s["response_len"]
                     and c["verdict"] == s["predicted_identifiable"]
                     and str(c["finish"]) == str(s.get("finish_reason"))]
            routes = sorted({c["route"] for c in match})
            if not match:
                unmatched.append((key, s["sample"]))
                e.update(route="unmatched")
            elif len(routes) > 1:
                ambiguous.append((key, s["sample"], routes))
                e.update(route="ambiguous:" + "|".join(routes))
            else:
                e.update(route=routes[0], strict_format_line=all(c["strict"] for c in match),
                         n_candidate_records=len(match))
            e["cell"] = None if s["predicted_identifiable"] is None else cell_of(s["predicted_identifiable"], row["identifiable"])
            samples.append(e)
        sample_entries.extend(samples)
        verdicts = [s["predicted"] for s in samples]
        usable = all(v is not None for v in verdicts) and len(verdicts) >= 2
        non_unanimous = usable and len(set(verdicts)) > 1
        routes = [s["route"] for s in samples]
        instances.append(dict(
            key=key, label=row["identifiable"], verdicts=verdicts, routes=routes,
            usable=usable, non_unanimous=non_unanimous,
            routes_differ=len(set(routes)) > 1,
            all_verdict_line=all(r == "verdict_line" for r in routes),
        ))
    nu = [i for i in instances if i["non_unanimous"]]
    m = json.loads((ROOT / spec["metrics"]).read_text(encoding="utf-8"))[spec["model"]]
    return dict(
        run=spec["run"], model=spec["model"], budget=spec["budget"],
        result_file=spec["rows"], log_file=spec["log"], metrics_file=spec["metrics"],
        estimand_fallback_rule="any JSON object in a fenced block",
        n_instances=len(rows), n_samples=len(sample_entries), n_log_ok_records=sum(len(v) for v in by_sha.values()),
        samples_unmatched=unmatched, samples_route_ambiguous=ambiguous,
        sample_route_counts=dict(Counter(e["route"] for e in sample_entries)),
        route_split_over_samples=route_split(sample_entries),
        n_non_unanimous=len(nu),
        shipped_n_non_unanimous=m["n_not_unanimous"],
        shipped_reproduced=(len(nu) == m["n_not_unanimous"]),
        non_unanimous_all_verdict_line=sum(1 for i in nu if i["all_verdict_line"]),
        non_unanimous_with_route_change=[i for i in nu if not i["all_verdict_line"]],
        non_unanimous_instances=nu,
        unanimous_but_routes_differ=[i for i in instances if not i["non_unanimous"] and i["routes_differ"]],
    )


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
        justification_runs=[audit_justify(s) for s in JUSTIFY_RUNS],
        repeat_sampling=[audit_repeat(s) for s in REPEAT_RUNS],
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
    for a in report["justification_runs"]:
        print(f"{a['run']} / {a['model']}: rows {a['n_result_rows']}, max tokens in log "
              f"{a['observed_max_output_plus_thoughts_in_log']}, truncated {len(a['truncated_keys'])}, "
              f"json blocks {a['responses_with_a_json_block']}, shipped false claims {a['shipped_false_claim_n']} "
              f"(reproduced: {a['shipped_metrics_reproduced']})")
        for c in ("false_claim", "correct_refusal"):
            print(f"   route split {c:16s}: {a['route_split'][c]}")
        if a["verdict_rederivation_mismatches"]:
            print(f"   VERDICT RE-DERIVATION MISMATCHES: {a['verdict_rederivation_mismatches']}")
    for a in report["repeat_sampling"]:
        print(f"{a['run']} / {a['model']}: instances {a['n_instances']}, samples {a['n_samples']}, "
              f"sample routes {a['sample_route_counts']}, unmatched {len(a['samples_unmatched'])}, "
              f"ambiguous {len(a['samples_route_ambiguous'])}")
        print(f"   non-unanimous {a['n_non_unanimous']} (shipped {a['shipped_n_non_unanimous']}, reproduced {a['shipped_reproduced']}); "
              f"all samples by VERDICT line: {a['non_unanimous_all_verdict_line']}; "
              f"with a route change: {len(a['non_unanimous_with_route_change'])}")
        for i in a["non_unanimous_with_route_change"]:
            print(f"     {i['key']}: verdicts {i['verdicts']} routes {i['routes']}")
        print(f"   unanimous but routes differ: {[(i['key'], i['routes']) for i in a['unanimous_but_routes_differ']]}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
