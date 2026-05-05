#!/usr/bin/env python3
"""
Download Denoising-AE checkpoint(s) from HuggingFace Hub.

Mirrors the upload layout: <repo>/saved_models/<id>.pt → ./saved_models/<id>.pt

Usage:
    set -a && source .env && set +a
    uv run python hf_download.py                        # latest .pt
    uv run python hf_download.py --all
    uv run python hf_download.py --checkpoint brats_dae.pt
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=os.environ.get("HF_REPO", "minh2k4/denoising-ae-brats"))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--out", default=".",
                        help="root dir; saved_models/ is created inside")
    parser.add_argument("--checkpoint", default=None,
                        help="filename under saved_models/ to fetch; defaults to the latest")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    api = HfApi(token=args.token)
    files = api.list_repo_files(repo_id=args.repo)
    pt_files = sorted(f for f in files if f.startswith("saved_models/") and f.endswith(".pt"))

    if not pt_files:
        raise SystemExit(f"No .pt files in repo {args.repo} under saved_models/.")

    if args.all:
        targets = pt_files
    elif args.checkpoint:
        target = f"saved_models/{args.checkpoint}"
        if target not in pt_files:
            raise SystemExit(f"{target} not found in repo. Available: {pt_files}")
        targets = [target]
    else:
        targets = [pt_files[-1]]   # alphabetically latest

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Repo: https://huggingface.co/{args.repo}")
    for t in targets:
        print(f"  -> {out / t}")

    for t in targets:
        local = hf_hub_download(repo_id=args.repo, filename=t,
                                local_dir=str(out), token=args.token)
        print(f"  done: {local}")
    print("\nAll done.")


if __name__ == "__main__":
    main()
