#!/usr/bin/env python3


import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = "codellama/CodeLlama-7b-Instruct-hf"
PATTERNS = ["*.json", "*.safetensors", "tokenizer.model", "LICENSE", "USE_POLICY.md"]
EXPECTED = ["config.json", "generation_config.json", "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors", "model.safetensors.index.json",
            "special_tokens_map.json", "tokenizer_config.json", "tokenizer.json",
            "tokenizer.model", "LICENSE", "USE_POLICY.md"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local-dir", default=str(ROOT / "models" / "CodeLlama-7b-Instruct-hf"))
    ap.add_argument("--check-only", action="store_true", help="only list missing files")
    args = ap.parse_args()
    dest = Path(args.local_dir)
    if not args.check_only:
        from huggingface_hub import snapshot_download
        dest.mkdir(parents=True, exist_ok=True)
        print(f"downloading {REPO} -> {dest}", flush=True)
        snapshot_download(repo_id=REPO, local_dir=str(dest), allow_patterns=PATTERNS)
    missing = [f for f in EXPECTED if not (dest / f).exists()]
    if missing:
        print(f"MISSING in {dest}: {', '.join(missing)}", file=sys.stderr)
        return 1
    print(f"all {len(EXPECTED)} expected files present in {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
