"""Create a searchable, self-contained index for a committed publication.

python -I -B research_finder.py PATH_TO_NEW_HTML --ref HEAD
"""
import argparse
import base64
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
import runpy


HERE = Path(__file__).resolve().parent
LEDGER = "metrics/research_entries.csv"
STAMP = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC)\s*(?:[•|]\s*)?")
REPORT_LINK = re.compile(r"\]\(([a-zA-Z0-9_.-]+\.md)(?:[#?][^)]*)?\)")
SAFE = re.compile(r"[a-zA-Z0-9._/-]+")
GUIDES = ("V2_5.md", "EXPERIMENTS.md", "PUBLICATION.md", "RECOVERY.md", "COMMANDS.md", "COSTS.md")


def need(ok, why):
    if not ok:
        raise ValueError(why)


def verify_path(p):
    need(SAFE.fullmatch(p) and all(part not in ("", ".", "..") for part in p.split("/")),
         "Unsupported public path")


def category(name):
    if name.endswith(".md"):
        return "Report"
    if name.endswith((".py", ".ps1", ".js")):
        return "Code"
    if name.startswith("metrics/"):
        return "Data"
    return "Other"


def journal(entries, read, paths):
    """Index recorded headings and actual references, without inferring a verdict."""
    lines, keys, items = {}, set(), []
    for r in csv.DictReader(StringIO(entries.decode("utf-8-sig"))):
        name, a, b = r["ledger"], int(r["start"]), int(r["end"])
        need(name in paths and re.fullmatch(r"LEDGER(?:_\d+)?\.md", name), "Unknown ledger")
        if name not in lines:
            lines[name] = read(name).decode("utf8").splitlines()
        data = lines[name]
        need(1 <= a <= b <= len(data) and (name, a) not in keys, "Invalid ledger range")
        keys.add((name, a))
        title = data[a - 1].lstrip("# ").replace("|", "/").strip()
        need(title == r["entry"], "Ledger entry differs from source")
        block = "\n".join(data[a - 1:b])
        references = sorted(set(REPORT_LINK.findall(block)) & paths)
        stamp = STAMP.match(title)
        date = stamp[1] if stamp else ""
        heading = title[stamp.end():] if stamp else title
        tags = " ".join(dict.fromkeys((r["heading_ids"] + " " + r["body_ids"]).split()))
        items.append([name, a, b, date, heading, tags, references])
    need(items, "Empty ledger table")
    return sorted(items, key=lambda r: r[3], reverse=True)


def snapshot(ref):
    """Use the same tree and split-list check as the publication verifier."""
    need(__debug__, "Use normal Python with assertions enabled")
    need(ref == "HEAD" or re.fullmatch(r"[0-9a-f]{40}", ref), "Use HEAD or a full revision")
    pub = runpy.run_path(str(HERE / "publication.py"))
    git, prefix = pub["git"], pub["PREFIX"]
    commit = git("rev-parse", "--verify", ref + "^{commit}").decode().strip()
    need(re.fullmatch(r"[0-9a-f]{40}", commit), "Unexpected commit name")

    def read(name):
        verify_path(name)
        return git("show", commit + ":" + prefix + name)

    tree = pub["names"](commit)
    count = pub["check"](tree, read)
    files = []
    for name, size, _ in tree:
        verify_path(name)
        if not pub["PART"].fullmatch(name):
            files.append([name, size, category(name)])
    paths = {f[0] for f in files}
    need(len(paths) == len(files) == count and LEDGER in paths, "Missing or duplicate entry")
    notes = journal(read(LEDGER), read, paths)
    return dict(commit=commit, digest=hashlib.sha256(read(pub["OUT"])).hexdigest(),
                files=files, journal=notes, guides=[name for name in GUIDES if name in paths])


def safe_json(data):
    # In particular, a heading cannot terminate the script element.
    return (json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
            .replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026"))


def render(data):
    template = (HERE / "research_finder.html").read_text("utf8")
    js = (HERE / "research_finder.js").read_text("utf8")
    payload = "const catalogue=" + safe_json(data) + ";\n" + js
    need("</script" not in payload.lower(), "Unexpected script boundary")
    need(template.count("/*FINDER*/") == template.count("FINDER_HASH") == 1,
         "Unexpected template")
    digest = base64.b64encode(hashlib.sha256(payload.encode("utf8")).digest()).decode()
    return template.replace("FINDER_HASH", digest).replace("/*FINDER*/", payload).encode("utf8")


def write_new(path, data):
    need(path.suffix.lower() == ".html", "Choose a new .html file")
    with path.open("xb") as f:
        f.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ref", default="HEAD")
    args = parser.parse_args()
    vault = snapshot(args.ref)
    result = render(vault)
    write_new(args.output, result)
    print(vault["commit"], len(vault["files"]), "files,", len(vault["journal"]),
          "ledger entries, HTML SHA-256", hashlib.sha256(result).hexdigest())
