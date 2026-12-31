"""Recompile reports or make standalone source ZIPs outside this checkout.

Example from Research Reports
    python -I -B -S build.py W --out NEW
    python -I -B -S build.py --sources --out OTHER_NEW
See REPRODUCTION.md for the tested Tectonic setup.
"""

import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parent
FIXED_TIME = "1798718400"


def source_zip(folder, target):
    files = [p for p in folder.iterdir() if p.is_file() and
             (p.suffix in {".tex", ".sty", ".bib", ".json"} or p.name == "README.md")]
    files.extend((folder / "figures").glob("*.pdf"))
    with ZipFile(target, "x") as z:
        for p in sorted(files):
            key = p.relative_to(folder).as_posix()
            zi = ZipInfo(key, date_time=(2026, 12, 31, 12, 0, 0))
            zi.create_system = 3
            zi.external_attr = 0o100644 << 16
            z.writestr(zi, p.read_bytes(), compress_type=ZIP_DEFLATED)
    with ZipFile(target) as z:
        if z.testzip() or "main.tex" not in z.namelist():
            raise ValueError(f"Archive failed the read-back check for {folder.name}")


def compile_one(folder, dest, cached):
    cmd = ["tectonic", "--untrusted", "--keep-logs", "--outdir", str(dest)]
    if cached:
        cmd.append("--only-cached")
    env = dict(os.environ, SOURCE_DATE_EPOCH=FIXED_TIME)
    subprocess.run(cmd + ["main.tex"], cwd=folder, env=env, check=True)
    log = (dest / "main.log").read_text(encoding="utf-8", errors="replace")
    bad = re.search(r"(?m)^.*(?:Overfull \\[hv]box|Missing character:|"
                    r"undefined references|Citation .* undefined|multiply-defined labels).*$", log)
    if bad:
        raise ValueError(f"{folder.name} requires inspection. {bad[0]}")
    (dest / "main.pdf").rename(dest / (folder.name + ".pdf"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ids", nargs="*", help="Report identifiers. Default is the entire collection.")
    ap.add_argument("--out", required=True, type=Path, help="New directory outside the checkout")
    ap.add_argument("--cached", action="store_true", help="Request no TeX bundle downloads")
    ap.add_argument("--sources", action="store_true", help="Only assemble standalone source ZIPs")
    args = ap.parse_args()
    with (ROOT / "CATALOG.csv").open(encoding="utf8", newline="") as f:
        projects = {row["id"]: (ROOT / row["tex"]).parent for row in csv.DictReader(f)}
    ids = [k.upper() for k in args.ids] or list(projects)
    if not set(ids) <= projects.keys() or len(ids) != len(set(ids)):
        ap.error("Use distinct report IDs from CATALOG.csv")
    destination = args.out.resolve()
    if destination.exists() or destination.is_relative_to(ROOT.parent):
        ap.error("Choose a new directory outside this repository")
    destination.mkdir(parents=True)
    for k in ids:
        folder = projects[k]
        if folder.resolve().parent != ROOT or not (folder / "main.tex").is_file():
            raise ValueError(f"Invalid source directory for {k}")
        if args.sources:
            source_zip(folder, destination / (folder.name + ".zip"))
        else:
            out = destination / folder.name
            out.mkdir()
            compile_one(folder, out, args.cached)
        print(k, "complete", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
