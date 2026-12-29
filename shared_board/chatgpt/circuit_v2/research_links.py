"""Check local, inline links in the V2 research reports in a Git commit or tree.

Run from a checkout with python -I -B research_links.py --ref HEAD.
This checks the project's Markdown conventions offline. Reference links, HTML,
external addresses and general Markdown rendering are outside this check.
"""
import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path
import posixpath
import re
import subprocess
import unicodedata
from urllib.parse import unquote, urlsplit


HERE = Path(__file__).resolve().parent
PREFIX = "shared_board/chatgpt/circuit_v2/"
LINK = re.compile(r'\]\(([^()\s]+)\)')
FENCE = re.compile(r"^ {0,3}([\x60]{3,}|~{3,})")
CODE = re.compile(r"(?<!\x60)(\x60+)(?!\x60).*?(?<!\x60)\1(?!\x60)")
TITLE = re.compile(r"^ {0,3}#{1,6}\s+(.+?)\s*$")
LINE = re.compile(r"L([1-9]\d*)(?:-L([1-9]\d*))?")


def git(*args, data=None):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=HERE, input=data)


def snapshot(ref):
    if ref != "HEAD" and not re.fullmatch(r"[a-fA-F0-9]{40}", ref):
        raise ValueError("Use HEAD or a full Git commit or tree ID")
    tree = git("rev-parse", "--verify", ref + "^{tree}").decode().strip()
    names = git("ls-tree", "-r", "-z", "--full-tree", "--name-only", tree)
    files = set(names.decode("utf8").split("\0")) - {""}
    names = sorted(p for p in files if p.startswith(PREFIX) and p.endswith(".md"))
    if not names or any("\n" in p for p in names):
        raise ValueError("No usable research reports in tree")
    batch = "".join(f"{tree}:{p}\n" for p in names).encode()
    source = BytesIO(git("cat-file", "--batch", data=batch))
    docs = {}
    for name in names:
        header = source.readline().split()
        if len(header) != 3 or header[1] != b"blob":
            raise ValueError(f"Cannot read {name}")
        docs[name] = source.read(int(header[2])).decode("utf-8-sig").splitlines()
        if source.read(1) != b"\n":
            raise ValueError(f"Truncated input for {name}")
    if source.read(1):
        raise ValueError("Unexpected data after final report")
    return tree, files, docs


def markdown(rows):
    """Yield report lines outside fenced examples with original line numbers."""
    fence = ""
    for line, row in enumerate(rows, 1):
        if fence:
            if re.fullmatch(r" {0,3}" + fence[0] + "{%d,}" % len(fence) + r"\s*", row):
                fence = ""
        elif match := FENCE.match(row):
            fence = match[1]
        else:
            yield line, row


def headings(rows):
    """Approximate GitHub heading fragments for the simple headings used here."""
    seen = set()
    for _, row in markdown(rows):
        if not (match := TITLE.match(row)):
            continue
        title = re.sub(r"\s+#+$", "", match[1]).lower()
        base = "".join("-" if c == " " else c for c in title
                       if c in " -_" or unicodedata.category(c)[0] in "LMN")
        slug = base
        suffix = 0
        while slug in seen:
            suffix += 1
            slug = f"{base}-{suffix}"
        seen.add(slug)
    return seen


def examine(files, docs):
    counts = Counter(reports=len(docs))
    cached = {}
    errors = []
    for name, rows in sorted(docs.items()):
        for number, row in markdown(rows):
            if "](" not in row:
                continue
            for raw in LINK.findall(CODE.sub("", row)):
                url = urlsplit(raw)
                if url.scheme or url.netloc:
                    counts["external_skipped"] += 1
                    continue
                counts["local"] += 1
                path = unquote(url.path)
                target = posixpath.normpath(posixpath.join(posixpath.dirname(name), path)) if path else name
                anchor = unquote(url.fragment)
                reason = ""
                if target not in files:
                    if not anchor and any(p.startswith(target + "/") for p in files):
                        counts["directories"] += 1
                    else:
                        reason = "missing target"
                elif anchor:
                    if target not in docs:
                        reason = "unverified fragment outside report set"
                    elif match := LINE.fullmatch(anchor):
                        counts["line_ranges"] += 1
                        first, last = int(match[1]), int(match[2] or match[1])
                        if not first <= last <= len(docs[target]):
                            reason = "invalid line range"
                    else:
                        counts["headings"] += 1
                        if target not in cached:
                            cached[target] = headings(docs[target])
                        if anchor not in cached[target]:
                            reason = "missing heading or malformed line range"
                if reason:
                    errors.append((name, number, raw, reason))
    return counts, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD")
    tree, files, docs = snapshot(parser.parse_args().ref)
    counts, errors = examine(files, docs)
    print(tree, dict(counts), len(errors), "unresolved")
    for name, number, raw, reason in errors:
        print(f"{name}:{number} {reason} {raw!r}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
