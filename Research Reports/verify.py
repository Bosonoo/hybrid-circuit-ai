"""Offline integrity checks for a pristine checkout of the reports directory.

Requires only Python 3.10 or later. To validate the numerical kit inputs too,
run restore.py --check in a full checkout. Neither command runs a study.
"""

import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys


HERE = Path(__file__).resolve().parent
LIST = "MANIFEST.csv"


def require(test, detail):
    if not test:
        raise ValueError(detail)


def read_csv(rel):
    with (HERE / rel).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def git_id(data):
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def check_manifest():
    seen = set()
    total = 0
    for entry in read_csv(LIST):
        name = entry["path"]
        pure = PurePosixPath(name)
        require(name and not pure.is_absolute() and str(pure) == name and
                ".." not in pure.parts and ":" not in name and "\\" not in name, name)
        require(name not in seen and name != LIST, f"Duplicate or self entry {name}")
        seen.add(name)
        path = HERE / pure
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(HERE),
                f"Missing or unsafe file {name}")
        data = path.read_bytes()
        require(len(data) == int(entry["bytes"]) and git_id(data) == entry["git_blob"]
                and hashlib.sha256(data).hexdigest() == entry["sha256"], f"Changed file {name}")
        total += len(data)
    actual = {p.relative_to(HERE).as_posix() for p in HERE.rglob("*") if p.is_file()}
    require(actual == seen | {LIST}, f"Unexpected files {sorted(actual - seen - {LIST})[:8]}")
    print(len(seen), "verified files plus manifest,", total, "bytes before manifest")


def check_catalog():
    reports = read_csv("CATALOG.csv")
    expected = set("ABCDEFGHIKLMNOPQSTUVW") | {"R", "W1", "W2"}
    require(len(reports) == len(expected) and {r["id"] for r in reports} == expected,
            "Unexpected catalogue entries")
    require(len({r["tex"] for r in reports}) == len(reports), "Duplicate source project")
    styles = set()
    for record in reports:
        k = record["id"]
        root = (HERE / record["tex"]).parent
        require(root.parent == HERE and root.name == Path(record["pdf"]).stem, k)
        preamble = (root / "main.tex").read_text(encoding="utf8")
        require(r"\newcommand{\ReportID}{" + k + "}" in preamble, k)
        require(r"\title{" + record["title"] + "}" in preamble, k)
        styles.add((root / "circuitreports.sty").read_bytes())
        require((HERE / record["pdf"]).read_bytes().startswith(b"%PDF-"), k)
        require((HERE / record["reader"]).read_bytes().startswith(b"%PDF-"), k)
        text = (root / "article.tex").read_text(encoding="utf8")
        for what in ("table", "figure"):
            require(text.count(r"\begin{" + what + "}") == int(record[what + "s"]), (k, what))
        pictures = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text)
        assets = {p.relative_to(root).as_posix() for p in (root / "figures").glob("*.pdf")}
        require(assets == set(pictures), f"Figure files disagree for {k}")
        if record["bib"]:
            require((HERE / record["bib"]).is_file(), k)
            refs = json.loads((root / "references.csl.json").read_bytes())
            require(len(refs) == int(record["references"]), k)
        if k in {"R", "W1", "W2"}:
            continue
        sources = (root / "sources.tex").read_text(encoding="utf8")
        ids = re.findall(r"\\bibitem\{([^}]+)\}", sources)
        cites = {v.strip() for c in re.findall(r"\\cite\{([^}]+)\}", text) for v in c.split(",")}
        require(len(ids) == len(set(ids)) == int(record["references"]) and set(ids) == cites,
                f"Bibliography mismatch for {k}")
    require(len(styles) == 1, "The local copies of the shared style diverge")
    print(len(reports), "projects,", sum(int(r["pages"]) for r in reports),
          "catalogued pages. Sources, figure paths and manuscript citations checked.")


if __name__ == "__main__":
    try:
        check_manifest()
        check_catalog()
    except (ValueError, KeyError, OSError) as error:
        sys.exit(str(error))
