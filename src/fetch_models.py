"""Download and PIN the local models.

Every model is resolved to a concrete commit SHA and downloaded at that SHA, so a
rerun months later gets byte-identical weights. The pins are written to
results/04_model_pins.json and every results table records which pin produced it.

Run:  python src/fetch_models.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Same instruct family at several sizes, so an edge-AUC scaling trend is a
# like-for-like comparison rather than a comparison across training recipes.
CAUSAL_LMS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
]
EMBEDDERS = ["sentence-transformers/all-MiniLM-L6-v2"]


def resolve_and_fetch(repo_id: str) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    info = api.model_info(repo_id)
    sha = info.sha
    print(f"  {repo_id} -> {sha}", flush=True)
    path = snapshot_download(
        repo_id, revision=sha,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.py"],
    )
    total = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    return dict(repo_id=repo_id, revision=sha, local_path=path,
                size_gib=round(total / 2**30, 2))


def main() -> None:
    only = sys.argv[1:] or None
    pins = {}
    out = ROOT / "results" / "04_model_pins.json"
    if out.exists():
        pins = json.loads(out.read_text(encoding="utf-8"))
    for repo in CAUSAL_LMS + EMBEDDERS:
        if only and repo not in only:
            continue
        try:
            pins[repo] = resolve_and_fetch(repo)
        except Exception as e:  # noqa: BLE001
            pins[repo] = dict(repo_id=repo, error=f"{type(e).__name__}: {e}")
            print(f"  FAILED {repo}: {e}", flush=True)
        out.write_text(json.dumps(pins, indent=2), encoding="utf-8")
    print(json.dumps(pins, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
