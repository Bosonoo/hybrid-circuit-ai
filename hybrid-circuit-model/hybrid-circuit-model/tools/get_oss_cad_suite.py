"""Download OSS CAD Suite for Windows from its GitHub releases and extract it (used by bringup.bat).

    py -3 tools/get_oss_cad_suite.py [destination parent, default C:\\]

Picks the newest release that has a Windows build, downloads it into your
Downloads folder (resuming isn't needed: it is skipped if already complete),
and extracts it so that <parent>\\oss-cad-suite\\environment.bat exists.
Progress also goes to logs/download.txt.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.github.com/repos/YosysHQ/oss-cad-suite-build/releases?per_page=10"
LOG = ROOT / "logs" / "download.txt"


def say(msg):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "bringup", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def pick(releases):
    def rank(a):
        n = a["name"].lower()
        return (0 if n.endswith(".exe") else 1 if n.endswith(".zip") else 2)
    for rel in releases:
        wins = [a for a in rel.get("assets", []) if "windows" in a["name"].lower() and "x64" in a["name"].lower()]
        if wins:
            return rel, sorted(wins, key=rank)[0]
    return None, None


def download(url, dest, size):
    if dest.exists() and dest.stat().st_size == size:
        say(f"  already downloaded: {dest}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "bringup"})
    t0, got, last = time.time(), 0, -1
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            pct = int(100 * got / max(size, 1))
            if pct != last and pct % 5 == 0:
                last = pct
                rate = got / max(time.time() - t0, 1e-6) / 1e6
                say(f"  {pct:3d}%  {got / 1e6:7.0f} of {size / 1e6:.0f} MB  ({rate:.1f} MB/s)")
    if got != size:
        raise RuntimeError(f"download stopped at {got} of {size} bytes")
    tmp.replace(dest)


def extract(archive, parent):
    name = archive.name.lower()
    say(f"  extracting into {parent} - a few minutes")
    if name.endswith(".exe"):                       # a 7-Zip self-extractor: -y no questions, -o where
        subprocess.run([str(archive), "-y", f"-o{parent}"], check=False)
    elif name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(parent)
    elif name.endswith((".tgz", ".tar.gz", ".tar.xz")):
        with tarfile.open(archive) as t:
            t.extractall(parent)
    else:                                           # e.g. .7z: Windows' own tar can read it
        subprocess.run(["tar", "-xf", str(archive), "-C", str(parent)], check=True)


def main():
    parent = Path(sys.argv[1] if len(sys.argv) > 1 else "C:\\")
    LOG.parent.mkdir(exist_ok=True)
    LOG.write_text("")
    target = parent / "oss-cad-suite" / "environment.bat"
    if target.exists():
        say(f"  already installed: {target.parent}")
        return 0
    say("  looking up the newest Windows build on GitHub...")
    releases = get_json(API)
    if releases:
        newest = releases[0]
        say(f"  newest release {newest.get('tag_name')}: " + ", ".join(a["name"] for a in newest.get("assets", [])))
    rel, asset = pick(releases)
    if asset is None:
        say("  none of the last 10 releases has a Windows x64 build")
        return 1
    say(f"  using {asset['name']} from release {rel.get('tag_name')}, {asset['size'] / 1e6:.0f} MB")
    dest = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Downloads" / asset["name"]
    download(asset["browser_download_url"], dest, asset["size"])
    extract(dest, parent)
    if not target.exists():
        say(f"  after extracting there is still no {target}")
        return 1
    say(f"  installed in {target.parent}; the download can be deleted: {dest}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001 - report anything, plainly
        say(f"  failed: {e}")
        sys.exit(1)
