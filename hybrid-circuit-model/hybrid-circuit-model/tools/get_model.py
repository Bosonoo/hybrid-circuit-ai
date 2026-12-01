"""Download a Hugging Face model into Claudes Folder\\models (used by get_model.bat).

    py -3 tools/get_model.py LiquidAI/LFM3-Omni-2B

Checks the free disk space and the graphics card first, then downloads every file
of the model's main branch. Safe to run again: it picks up where it stopped.
Log: logs/model_download.txt.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT.parents[1] / "models"          # Claudes Folder\models
LOG = ROOT / "logs" / "model_download.txt"


def say(msg=""):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def main():
    repo = sys.argv[1] if len(sys.argv) > 1 else "LiquidAI/LFM3-Omni-2B"
    LOG.parent.mkdir(exist_ok=True)
    LOG.write_text("", encoding="utf-8")
    dest = MODELS / repo.split("/")[-1]
    dest.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest).free / 1e9
    say(f"Model: {repo}")
    say(f"Into: {dest}")
    say(f"Free disk space there: {free:.0f} GB")
    if free < 7:
        say("Not enough room: about 4.5 GB is needed, plus some spare.")
        return 1
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        say("Graphics card: " + (q.stdout.strip() or q.stderr.strip() or "none reported"))
    except Exception as e:  # noqa: BLE001
        say(f"Graphics card: nvidia-smi didn't run ({e})")
    import huggingface_hub
    from huggingface_hub import snapshot_download
    try:
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    except ImportError:
        from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
    say(f"huggingface_hub {huggingface_hub.__version__}; downloading (about 4.5 GB)...")
    t0 = time.time()
    try:
        snapshot_download(repo_id=repo, local_dir=str(dest))
    except GatedRepoError:
        say("This model asks you to accept its terms on huggingface.co and log in first.")
        return 1
    except RepositoryNotFoundError:
        say("Hugging Face says there is no such model (or it's private).")
        return 1
    files = sorted(p for p in dest.rglob("*") if p.is_file() and ".cache" not in p.parts)
    total = sum(p.stat().st_size for p in files)
    say(f"Done in {time.time() - t0:.0f} s: {len(files)} files, {total / 1e9:.2f} GB")
    for p in files:
        say(f"  {p.relative_to(dest)}  {p.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001 - report it plainly
        say(f"Stopped: {type(e).__name__}: {e}")
        sys.exit(1)
