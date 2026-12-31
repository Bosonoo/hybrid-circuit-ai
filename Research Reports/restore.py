"""Recover the December 2026 packages from their original bytes.

Run from a checkout with Python 3.10 or later. No training, external packages,
shell commands or code execution from a kit. Never write into the checkout.
See REPRODUCTION.md for the difference between a kit and the new typesetting.
"""

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import io
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED
import zlib


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
INDEX = HERE / "Original" / "Inputs"
RESEARCH = REPO / "shared_board" / "chatgpt" / "circuit_v2"
PREFIX = "Complete-Circuit-research"
DIGEST = "bd3b33b6fb397f6f89e2dc5c2da8750942c768024f7d859beb73522a89684c6b"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def relative(name):
    p = PurePosixPath(name)
    require(re.fullmatch(r"[-A-Za-z0-9_+./]+", name) and p.parts and
            not p.is_absolute() and ".." not in p.parts and p.as_posix() == name,
            "Invalid member path")
    return p


def table(name):
    with (INDEX / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def index():
    objects, files, entries = {}, {}, defaultdict(list)
    for r in table("objects.csv"):
        h = r["sha256"]
        require(h not in objects and re.fullmatch("[0-9a-f]{64}", h), h)
        require(re.fullmatch("[0-9a-f]{40}", r["git_blob"]), "Invalid blob")
        relative(r["path"])
        objects[h] = r
    for r in table("files.csv"):
        name = str(relative(r["file"]))
        require(name not in files and r["kind"] in {"file", "kit", "tex"}, name)
        files[name] = r
    for r in table("members.csv"):
        name = r["archive"]
        require(files[name]["kind"] != "file" and r["sha256"] in objects, name)
        entries[name].append((str(relative(r["member"])), r["sha256"]))
    used = set()
    for name, r in files.items():
        items = entries[name]
        require(len(items) == int(r["members"]) == len({p.casefold() for p, h in items}), name)
        if r["kind"] == "file":
            require(not items and r["sha256"] in objects, name)
            used.add(r["sha256"])
        else:
            require(items and (r["day"], r["level"]) in {("30", "7"), ("31", "6")}, name)
            used.update(h for p, h in items)
    require(used == set(objects), "Unreferenced or unlisted material")
    return objects, files, entries


def read_object(row):
    origins = {"research": RESEARCH, "report": HERE, "license": REPO}
    base = origins[row["source"]]
    path = relative(row["path"])
    if row["source"] == "license":
        require(str(path) == "LICENSE", path)
    p = (base / path).resolve()
    require(p.is_relative_to(base), "Unexpected link")
    data = p.read_bytes() if p.is_file() else None

    def ok(b):
        return (b is not None and len(b) == int(row["bytes"]) and
                sha256(b).hexdigest() == row["sha256"])

    if not ok(data) and row["source"] == "research" and (REPO / ".git").exists():
        # Future revisions of a study may change its working file. Ask the
        # local Git object store for the exact historical version in that case.
        proc = subprocess.run(["git", "--no-replace-objects", "cat-file", "blob", row["git_blob"]],
                              cwd=REPO, env=dict(os.environ, GIT_NO_LAZY_FETCH="1"),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode == 0:
            data = proc.stdout
    require(ok(data), f"Missing or changed input {path}. Use the full research checkout with LF endings.")
    return data


def write_zip_member(out, name, data, day, level, store=False):
    info = ZipInfo(name, date_time=(2026, 12, day, 0, 0, 0))
    info.create_system = 3 if day == 30 else 0
    info.external_attr = 0o100644 << 16
    out.writestr(info, data, compress_type=ZIP_STORED if store else ZIP_DEFLATED,
                 compresslevel=level)


def packed(r, items, objects):
    if r["kind"] == "file":
        return read_object(objects[r["sha256"]])
    stream = io.BytesIO()
    with ZipFile(stream, "w") as kit:
        for name, key in items:
            write_zip_member(kit, name, read_object(objects[key]), int(r["day"]), int(r["level"]))
    return stream.getvalue()


def bundle(output, objects, files, entries):
    # Compressor implementations can differ. Keep the member-level verifier
    # independent of exact DEFLATE output. Refuse any non-identical archive.
    target = output / (PREFIX + ".zip")
    with io.BytesIO() as raw:
        with ZipFile(raw, "w") as out:
            for name, r in sorted(files.items()):
                data = packed(r, entries[name], objects)
                require(sha256(data).hexdigest() == r["sha256"] and len(data) == int(r["bytes"]),
                        f"Original ZIP bytes differ for {name} with zlib {zlib.ZLIB_RUNTIME_VERSION}. "
                        "Try CPython 3.12.14 with zlib 1.3.2 or recover the unpacked kit directly.")
                write_zip_member(out, PREFIX + "/" + name, data, 31, 6, name.endswith(".zip"))
        require(sha256(raw.getbuffer()).hexdigest() == DIGEST, "Outer archive differs")
        output.mkdir(parents=True, exist_ok=False)
        with target.open("xb") as f:
            f.write(raw.getbuffer())
        print(target.name, len(raw.getbuffer()), "bytes. SHA-256", DIGEST)


def unpack(study, output, objects, files, entries):
    if study in ("G", "H"):
        study = "GH"
    if study in ("K", "L"):
        study = "KL"
    kits = [entries[name] for name, r in files.items()
            if r["kind"] == "kit" and r["study"] == study]
    require(len(kits) == 1, "Choose a listed study or use --list")
    items = kits[0]
    prefix = relative(items[0][0]).parts[0]
    require(all(relative(n).parts[0] == prefix and len(relative(n).parts) > 1
                for n, h in items), "Mixed kit roots")
    # Check every original input before making any output.
    for h in sorted({key for n, key in items}):
        read_object(objects[h])
    output.mkdir(parents=True, exist_ok=False)
    for name, key in items:
        p = output.joinpath(*relative(name).parts[1:])
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as f:
            f.write(read_object(objects[key]))
        require(sha256(p.read_bytes()).hexdigest() == key, "Write check failed")
    print(study, len(items), "verified files. Start with README.md in the new directory.")


def main():
    objects, files, entries = index()
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--list", action="store_true")
    opts.add_argument("--check", action="store_true", help="Check every input without writing")
    opts.add_argument("--kit", metavar="STUDY", help="Extract one complete numerical kit")
    opts.add_argument("--bundle", action="store_true", help="Recreate the original release ZIP exactly")
    parser.add_argument("--out", type=Path, help="New directory outside the checkout")
    args = parser.parse_args()
    if args.list or args.check:
        require(args.out is None, "These checks do not write files")
        if args.list:
            for n, r in sorted(files.items(), key=lambda item: item[1]["study"]):
                if r["kind"] == "kit":
                    print(f'{r["study"]:>2}  {r["members"]:>3}  {Path(n).stem}')
        else:
            size = sum(len(read_object(obj)) for obj in objects.values())
            print(len(objects), "unique inputs verified,", size, "bytes,",
                  sum(map(len, entries.values())), "archive members")
        return
    require(args.out is not None, "Supply --out NEW_DIRECTORY")
    dest = args.out.resolve()
    require(not dest.is_relative_to(REPO) and not dest.exists(), "Choose a new folder outside Git")
    if args.bundle:
        bundle(dest, objects, files, entries)
    else:
        unpack(args.kit.upper(), dest, objects, files, entries)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(str(exc))
