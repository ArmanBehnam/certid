"""Construction constraint check: structure must not predict the label.

This is a GATE, not a measurement. If it fails, the phantom-latent matching did
not work and the build must be adjusted -- no LLM scoring may run on a
construction that has not passed.

Run:  python src/check_band.py [instances.jsonl] [--lo 0.45 --hi 0.55]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from edge_task import build_edge_items, label_ambiguity, load_instances  # noqa: E402
from phantom import verify_band  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = Path(args[0]) if args else ROOT / "results" / "03_instances.jsonl"
    lo, hi = 0.45, 0.55
    for i, a in enumerate(sys.argv):
        if a == "--lo":
            lo = float(sys.argv[i + 1])
        if a == "--hi":
            hi = float(sys.argv[i + 1])

    insts = load_instances(path)
    items = build_edge_items(insts)
    band = verify_band(items, lo, hi)
    amb = label_ambiguity(items)

    out = dict(
        instances_file=str(path.name),
        n_instances=len(insts),
        band_check=band,
        ambiguity=amb,
    )
    dest = ROOT / "results" / "03_band_check.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"instances {len(insts)}   edge items {band['n_items']}")
    print(f"pooled structural AUC = {band['pooled_structural_auc']}  "
          f"band {band['band']}  -> {'IN BAND' if band['pooled_in_band'] else 'OUT OF BAND'}")
    print(f"features out of band: {band['n_features_out_of_band']}")
    for f, a in sorted(band["per_feature_auc"].items(), key=lambda kv: -abs((kv[1] or .5) - .5)):
        flag = "  <-- OUT" if f in band["features_out_of_band"] else ""
        print(f"   {f:22s} {a}{flag}")
    print(f"\nname-only ambiguity ceiling: {amb['max_achievable_auc_name_only']} "
          f"({100*amb['frac_pairs_with_both_labels']:.1f}% of pairs carry both labels)")
    print(f"\nPASSES: {band['passes']}")
    sys.exit(0 if band["passes"] else 3)


if __name__ == "__main__":
    main()
