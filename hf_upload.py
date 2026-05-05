#!/usr/bin/env python3
"""
Upload Denoising-AE checkpoint(s) to a HuggingFace Hub model repo.

Layout on the Hub:
    <repo>/saved_models/<id>.pt

Usage:
    set -a && source .env && set +a
    uv run python hf_upload.py                    # latest .pt in saved_models/
    uv run python hf_upload.py --all              # every .pt
    uv run python hf_upload.py --checkpoint brats_dae.pt
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, login


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=os.environ.get("HF_REPO", "minh2k4/denoising-ae-brats"))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--saved_dir", default="./saved_models")
    parser.add_argument("--checkpoint", default=None,
                        help="filename inside --saved_dir; defaults to the latest *.pt")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    if not args.token:
        raise SystemExit("HF_TOKEN missing. Put it in .env or pass --token.")
    login(token=args.token)
    api = HfApi()
    api.create_repo(repo_id=args.repo, repo_type="model", exist_ok=True, private=args.private)

    saved = Path(args.saved_dir)
    if args.all:
        files = sorted(saved.glob("*.pt"))
    elif args.checkpoint:
        p = saved / args.checkpoint
        files = [p] if p.exists() else []
    else:
        candidates = sorted(saved.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        files = candidates[:1]

    if not files:
        raise SystemExit(f"No .pt files in {saved}.")

    print(f"Repo: https://huggingface.co/{args.repo}")
    for f in files:
        size_mb = f.stat().st_size / 1e6
        remote = f"saved_models/{f.name}"
        print(f"  Uploading {f.name} ({size_mb:.1f} MB) -> {remote}")
        api.upload_file(
            path_or_fileobj=str(f),
            path_in_repo=remote,
            repo_id=args.repo,
            repo_type="model",
        )

    print(f"\nDone. https://huggingface.co/{args.repo}/tree/main")


if __name__ == "__main__":
    main()
