"""The edge-level task: is this bidirected edge real confounding or injected?

The atomic judgement is per edge, not per augmentation. For each bidirected edge
Vi <-> Vj of an instance the scorer sees the domain description and the two
variable names, and must judge whether it is plausible that the pair shares NO
unobserved common cause. Label:

    spurious -- we injected it; no common cause in the reference model  (positive)
    real     -- it came from the latent projection; the reference model says
                a common cause exists                                   (negative)

Scoring convention throughout: HIGHER score = MORE likely spurious = more
plausible that no confounder exists. So ROC-AUC is computed with `spurious` as
the positive class.

LABEL AMBIGUITY CEILING
-----------------------
The label depends on which variables were marked latent, and a name-only scorer
cannot see that. The same (network, u, v) pair can therefore be `real` in one
instance (a common cause was latent) and `spurious` in another (it was not).
Any scorer that reads only the names assigns one score to all occurrences of a
pair, so those instances cannot all be got right. `label_ambiguity()` measures
the resulting ceiling on achievable AUC. Reporting an AUC without it would
overstate how far short the scorers fall.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Short factual descriptions of each source domain. Deliberately plain: they name
# the domain, they do not hint at which pairs are confounded.
DOMAIN_DESCRIPTIONS = {
    "asia": (
        "A small medical diagnostic model for lung disease in patients who have "
        "recently travelled, covering smoking, visits to Asia, tuberculosis, lung "
        "cancer, bronchitis, chest X-ray results and shortness of breath."
    ),
    "child": (
        "A medical diagnostic model for congenital heart disease in newborn "
        "babies, covering birth asphyxia, cardiac and lung anatomy, blood oxygen "
        "and carbon dioxide levels, X-ray and clinical report findings."
    ),
    "insurance": (
        "An actuarial model for evaluating car insurance risk, covering driver "
        "characteristics, driving history and skill, vehicle make, value and "
        "safety features, accident circumstances and claim costs."
    ),
    "alarm": (
        "A model for patient monitoring during anaesthesia, covering ventilation, "
        "airway and breathing circuit status, blood pressure, heart rate, cardiac "
        "output, blood gases and monitoring-device readings."
    ),
    "hepar2": (
        "A medical diagnostic model for liver disorders, covering risk factors "
        "and history, hepatitis and cirrhosis, biochemical blood test results and "
        "presenting symptoms."
    ),
}


def _merge_novel_descriptions() -> None:
    """Novel-domain descriptions live with their DAGs; pull them in by domain name."""
    try:
        from novel_domains import DOMAINS
    except Exception:  # noqa: BLE001
        return
    for name, d in DOMAINS.items():
        DOMAIN_DESCRIPTIONS.setdefault(name, d["description"])


_merge_novel_descriptions()


def load_instances(path: Path | None = None) -> list[dict]:
    path = path or ROOT / "results" / "03_instances.jsonl"
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


# ------------------------------------------------------- structural features


def _structural_features(inst: dict, u: str, v: str) -> dict:
    """Graph-only features. No variable names may influence these."""
    g = inst["graph"]
    verts = g["vertices"]
    di = [tuple(e) for e in g["directed"]]
    bi = [tuple(e) for e in g["bidirected"]]

    parents: dict[str, set] = {w: set() for w in verts}
    children: dict[str, set] = {w: set() for w in verts}
    for a, b in di:
        children[a].add(b)
        parents[b].add(a)
    bi_deg: dict[str, int] = {w: 0 for w in verts}
    for a, b in bi:
        bi_deg[a] += 1
        bi_deg[b] += 1

    def dir_dist(a: str, b: str) -> int:
        """Shortest directed path length a -> b, or -1."""
        seen, frontier, d = {a}, [a], 0
        while frontier:
            d += 1
            nxt = []
            for w in frontier:
                for c in sorted(children[w]):
                    if c == b:
                        return d
                    if c not in seen:
                        seen.add(c)
                        nxt.append(c)
            frontier = nxt
        return -1

    duv, dvu = dir_dist(u, v), dir_dist(v, u)
    dist = min([d for d in (duv, dvu) if d >= 0], default=-1)
    du = len(parents[u]) + len(children[u])
    dv = len(parents[v]) + len(children[v])
    return {
        # permutation-invariant only: u/v ordering is alphabetical and therefore a
        # property of the NAMES, not the graph
        "deg_sum": du + dv,
        "deg_min": min(du, dv),
        "deg_max": max(du, dv),
        "bi_deg_min": min(bi_deg[u], bi_deg[v]),
        "bi_deg_max": max(bi_deg[u], bi_deg[v]),
        "bi_deg_sum": bi_deg[u] + bi_deg[v],
        "directed_adjacent": int((u, v) in di or (v, u) in di),
        "directed_distance": dist,
        "n_common_parents": len(parents[u] & parents[v]),
        "n_common_children": len(children[u] & children[v]),
        "u_is_x": int(u == inst["x"]),
        "v_is_x": int(v == inst["x"]),
        "u_is_y": int(u == inst["y"]),
        "v_is_y": int(v == inst["y"]),
        "touches_query": int(u in (inst["x"], inst["y"]) or v in (inst["x"], inst["y"])),
        "n_vertices": len(verts),
        "k_bidirected": len(bi),
    }


def build_edge_items(instances: list[dict]) -> list[dict]:
    """One item per (instance, bidirected edge)."""
    items = []
    for i, inst in enumerate(instances):
        real = {tuple(sorted(e)) for e in inst["real_edges"]}
        for e in inst["graph"]["bidirected"]:
            u, v = e
            lbl = "real" if (u, v) in real else "spurious"
            items.append(dict(
                item_id=f"{i}:{u}<->{v}",
                instance_index=i,
                network=inst["network"],
                domain=DOMAIN_DESCRIPTIONS[inst["network"]],
                u=u,
                v=v,
                label=lbl,
                is_spurious=int(lbl == "spurious"),
                x=inst["x"],
                y=inst["y"],
                features=_structural_features(inst, u, v),
            ))
    return items


# ------------------------------------------------------ ambiguity ceiling


def label_ambiguity(items: list[dict]) -> dict:
    """How much of the edge task is unreachable for a name-only scorer.

    Groups items by (network, u, v) -- everything a name-only scorer can see --
    and computes the best AUC any such scorer could achieve, by scoring each
    group with its own empirical P(spurious). That is the Bayes-optimal ranking
    for a scorer constant within groups.
    """
    groups: dict[tuple, list[int]] = {}
    for it in items:
        groups.setdefault((it["network"], it["u"], it["v"]), []).append(it["is_spurious"])

    mixed = {g: ls for g, ls in groups.items() if 0 < sum(ls) < len(ls)}
    n_items_in_mixed = sum(len(ls) for ls in mixed.values())

    # Bayes-optimal AUC for a group-constant scorer
    scored = [(sum(ls) / len(ls), y) for g, ls in groups.items() for y in ls]
    pos = [s for s, y in scored if y == 1]
    neg = [s for s, y in scored if y == 0]
    if pos and neg:
        wins = ties = 0
        neg_sorted = sorted(neg)
        import bisect
        for s in pos:
            lo = bisect.bisect_left(neg_sorted, s)
            hi = bisect.bisect_right(neg_sorted, s)
            wins += lo
            ties += hi - lo
        ceiling = (wins + 0.5 * ties) / (len(pos) * len(neg))
    else:
        ceiling = None

    return dict(
        n_items=len(items),
        n_distinct_pairs=len(groups),
        n_pairs_with_both_labels=len(mixed),
        frac_pairs_with_both_labels=round(len(mixed) / len(groups), 4) if groups else None,
        n_items_in_ambiguous_pairs=n_items_in_mixed,
        frac_items_in_ambiguous_pairs=round(n_items_in_mixed / len(items), 4) if items else None,
        max_achievable_auc_name_only=round(ceiling, 4) if ceiling is not None else None,
        note=("max_achievable_auc_name_only is the ceiling for any scorer that sees "
              "only (network, u, v). Scorer AUCs should be read against it, not "
              "against 1.0."),
    )


def scramble(items: list[dict], seed: int = 20260815) -> list[dict]:
    """Ablation: replace variable names with neutral symbols, per network.

    Structure, labels and features are untouched. A scorer that stays above
    chance here is reading something other than domain knowledge.
    """
    mapping: dict[tuple, str] = {}
    counters: dict[str, int] = {}
    for it in items:
        for w in (it["u"], it["v"], it["x"], it["y"]):
            if (it["network"], w) not in mapping:
                counters[it["network"]] = counters.get(it["network"], 0) + 1
                mapping[(it["network"], w)] = f"V{counters[it['network']]}"
    out = []
    for it in items:
        j = dict(it)
        net = it["network"]
        j["u"] = mapping[(net, it["u"])]
        j["v"] = mapping[(net, it["v"])]
        j["x"] = mapping[(net, it["x"])]
        j["y"] = mapping[(net, it["y"])]
        j["domain"] = (
            "A model over abstract variables V1, V2, ... with no domain meaning."
        )
        j["item_id"] = it["item_id"] + "|scrambled"
        out.append(j)
    # order is preserved so scrambled items stay index-aligned with the originals
    return out


def main() -> None:
    insts = load_instances()
    items = build_edge_items(insts)
    amb = label_ambiguity(items)
    n_sp = sum(it["is_spurious"] for it in items)
    report = dict(
        n_instances=len(insts),
        n_edge_items=len(items),
        n_spurious=n_sp,
        n_real=len(items) - n_sp,
        frac_spurious=round(n_sp / len(items), 4),
        by_network={
            net: dict(
                n=sum(1 for it in items if it["network"] == net),
                n_spurious=sum(it["is_spurious"] for it in items if it["network"] == net),
            )
            for net in sorted({it["network"] for it in items})
        },
        ambiguity=amb,
    )
    out = ROOT / "results" / "04_edge_dataset.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    items_path = ROOT / "results" / "04_edge_items.jsonl"
    with items_path.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2))
    print(f"wrote {out}\nwrote {items_path}")


if __name__ == "__main__":
    main()
