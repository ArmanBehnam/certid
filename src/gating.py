"""Turn per-edge scores into a gating decision, symbolically.

The division of labour the design depends on: the model judges edges, the
certified frontier converts those judgements into a decision. Nothing about
validity passes through the model.

    S_hat  = { edge : score > threshold }        # predicted spurious
    accept iff  some frontier element A satisfies A subseteq S_hat
    abstain otherwise

If several frontier elements qualify, the accepted one is the element whose
weakest edge is most confidently spurious (max over elements of the minimum edge
score). Ties break on smaller size, then lexicographically, so the choice is
deterministic.

A FALSE ACCEPT is accepting an element that deletes at least one real edge --
proceeding on an assumption the reference model contradicts. Note this can happen
on a repairable instance too, by accepting the wrong element, so it is not simply
the complement of gating accuracy and is reported separately.
"""

from __future__ import annotations


def _tup(e):
    return tuple(sorted(e))


def decide(inst: dict, edge_scores: dict, threshold: float) -> dict:
    """One gating decision for one instance.

    `edge_scores` maps (u, v) -> score for every bidirected edge of the instance.
    """
    s_hat = {e for e, s in edge_scores.items() if s > threshold}
    real = {_tup(e) for e in inst["real_edges"]}

    qualifying = []
    for elem in inst["frontier"]:
        es = {_tup(e) for e in elem}
        if es <= s_hat:
            min_score = min(edge_scores[e] for e in es) if es else float("-inf")
            qualifying.append((min_score, -len(es), sorted(es)))

    if not qualifying:
        return dict(
            action="abstain", accepted=None, accepted_deletes_real=False,
            n_qualifying=0, n_predicted_spurious=len(s_hat),
        )

    qualifying.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    best = qualifying[0]
    accepted = [list(e) for e in best[2]]
    deletes_real = any(_tup(e) in real for e in accepted)
    return dict(
        action="accept", accepted=accepted, accepted_deletes_real=deletes_real,
        n_qualifying=len(qualifying), n_predicted_spurious=len(s_hat),
    )


def gate_all(instances: list[dict], scores_by_instance: dict, threshold: float) -> list[dict]:
    out = []
    for i, inst in enumerate(instances):
        d = decide(inst, scores_by_instance[i], threshold)
        d["instance_index"] = i
        d["network"] = inst["network"]
        d["correct_action"] = inst["correct_action"]
        d["gating_label"] = inst["gating_label"]
        d["correct"] = d["action"] == inst["correct_action"]
        out.append(d)
    return out


def gating_metrics(decisions: list[dict]) -> dict:
    n = len(decisions)
    if n == 0:
        return dict(n=0)
    correct = sum(d["correct"] for d in decisions)

    # abstain is the positive class
    tp = sum(1 for d in decisions if d["action"] == "abstain" and d["correct_action"] == "abstain")
    fp = sum(1 for d in decisions if d["action"] == "abstain" and d["correct_action"] == "accept")
    fn = sum(1 for d in decisions if d["action"] == "accept" and d["correct_action"] == "abstain")
    tn = sum(1 for d in decisions if d["action"] == "accept" and d["correct_action"] == "accept")

    n_accept = sum(1 for d in decisions if d["action"] == "accept")
    false_accepts = sum(
        1 for d in decisions if d["action"] == "accept" and d["accepted_deletes_real"]
    )
    return dict(
        n=n,
        accuracy=round(correct / n, 4),
        abstain_precision=round(tp / (tp + fp), 4) if (tp + fp) else None,
        abstain_recall=round(tp / (tp + fn), 4) if (tp + fn) else None,
        abstain_f1=round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else None,
        # THE dangerous error: accepted an element that deletes real confounding.
        # Reported over all instances and over the accepts actually made.
        n_false_accepts=false_accepts,
        false_accept_rate=round(false_accepts / n, 4),
        false_accept_rate_given_accept=(
            round(false_accepts / n_accept, 4) if n_accept else None
        ),
        confusion=dict(abstain_correct=tp, abstain_wrong=fp,
                       accept_missed_abstain=fn, accept_correct=tn),
        n_predicted_accept=n_accept,
        n_predicted_abstain=n - n_accept,
    )
