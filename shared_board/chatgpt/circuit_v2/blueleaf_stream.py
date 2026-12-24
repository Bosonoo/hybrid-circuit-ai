"""BLUELEAF. Public NVIDIA data in local rolling ranges. No code, pickle or prompts executed.

See BLUELEAF.md for attribution. Only the owner-approved fixed release is accepted.
A private working directory OUTSIDE any git checkout is required.
"""
import collections
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time
import unicodedata
import urllib.parse
import urllib.request

REV = "e75cb65e447778d136d0a64ecc08f33b200e5b4c"
SOURCE = "nvidia/Nemotron-SFT-Instruction-Following-Chat-v3"
FILES = {
    "instruction_following": (3207634605, "791a7397d198187f3592182962b09f7a17a84b6e9b021410dd29bb1766b5a4ba"),
    "chat": (17042669218, "1164a2b5665acd54dce422518957d01629c57553cc09a36cff2c75ee2c84e0f6"),
}
VERSION = 1
RANGE = 128 * 2**20
LIMIT = 5_000_000_000
MAX_LINE = 16 * 2**20
SENSITIVE = re.compile(
    r"@|(?:https?|ftp|file)://|www\.|[\\][/\\]|[a-z]:\\|/(?:home|users|root|etc)/|"
    r"\d(?:[ .()\-]?\d){6,}|\b(?:\d{1,3}\.){3}\d{1,3}\b|"
    r"\b(?:phone|mobile number|passwords?|passcode|credit card|billing|passport|birthdate|"
    r"social security|ssn|private key|api[ _-]?key|email|e-mail|my address|patient|diagnosis|"
    r"therapist|medical|depression|sexual|suicid\w*|bank account|personal data)\b|"
    r"[A-Za-z0-9+/=_-]{40}", re.I)
UNSUITED = re.compile(
    r"\b(?:malware|ransomware|exploits?|exploitation|hacking|phishing|bypass|shellcode|"
    r"weapons?|detonat\w*|porn\w*|nsfw|jailbreak|methamphetamine|narcotic\w*|"
    r"bioweapon\w*|encrypt\w*|cryptanaly\w*|decrypt\w*|"
    r"mmlu|gsm8k|humaneval|swe-bench|ifeval|bigbench|hellaswag|arc-challenge)\b|"
    r"<\|?|(?:ignore|disregard) (?:all |the )?(?:previous|above|prior|system) (?:instruction|message)|"
    r"(?im:^\s*(?:assistant|system|developer|user)\s*:)", re.I)
PUNCT = str.maketrans({"“":'"',"”":'"',"’":"'","‘":"'","—":" - ","–":"-","…":"...",
                       "•":"-","−":"-","‐":"-","‑":"-","\u00a0":" "})


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def private(folder):
    folder = Path(folder).resolve(strict=True)
    assert folder.is_dir() and folder.parent != folder
    assert not any((p / ".git").exists() for p in (folder, *folder.parents))
    return folder


def saved(p, record):
    tmp = p.with_suffix(".partial")
    tmp.write_text(json.dumps(record, sort_keys=True, separators=(",", ":")), encoding="ascii")
    tmp.replace(p)


def release(s):
    return json.loads(s.read_text(encoding="ascii"))


def clean(v):
    return unicodedata.normalize("NFKC", v).replace("\r\n", "\n").translate(PUNCT).strip()


def screen(msg):
    if not isinstance(msg, list) or not msg:
        return "schema", None
    if not all(isinstance(m, dict) for m in msg):
        return "schema", None
    system = ""
    if msg[0].get("role") == "system":
        system = msg[0].get("content") or ""
        msg = msg[1:]
    if not msg or any(m.get("content") is None for m in msg):
        return "missing", None
    if len(msg) % 2 or any(m.get("role") != ("user", "assistant")[i % 2]
                          or m.get("tool_calls") for i, m in enumerate(msg)):
        return "schema", None
    plain = [system] + [m["content"] for m in msg]
    if any(not isinstance(s, str) for s in plain):
        return "schema", None
    if sum(map(len, plain)) > 250000:
        return "oversize", None
    seq = [clean(s) for s in plain]
    if any(not s for s in seq[1:]):
        return "empty", None
    text = "\n".join(seq)
    if SENSITIVE.search(text):
        return "sensitive_pattern", None
    if UNSUITED.search(text):
        return "scope_pattern", None
    if not text.isascii() or re.search(r"[^\x20-\x7e\n\t]", text):
        return "alphabet", None
    if len(re.findall(r"[A-Za-z]+", seq[-1])) < 1:
        return "no_words", None
    return "accepted", seq


class PublicOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urllib.parse.urlsplit(newurl)
        host = url.hostname or ""
        if (url.scheme != "https" or url.username is not None or url.port not in (443, None)
                or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co")))):
            raise ValueError("foreign redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def raw(split, start, end):
    """Inclusive range. On a disconnect retry exactly the unconsumed suffix."""
    url = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REV}/data/{split}.jsonl"
    opener = urllib.request.build_opener(PublicOnly)
    size = FILES[split][0]
    fails = 0
    while start <= end:
        req = urllib.request.Request(url, headers={"Accept-Encoding": "identity",
                                                 "Range": f"bytes={start}-{end}"})
        try:
            with opener.open(req, timeout=90) as f:
                if (f.status != 206 or
                        f.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"):
                    raise IOError("unexpected range")
                while start <= end:
                    block = f.read(min(512 * 1024, end + 1 - start))
                    if not block:
                        raise IOError("incomplete")
                    start += len(block)
                    yield block
                return
        except Exception as exc:
            fails += 1
            # No URLs, redirect queries, exception strings or material printed.
            print("retry", split, start, type(exc).__name__, getattr(exc, "code", 0), flush=True)
            if fails >= 6:
                raise RuntimeError("range interrupted") from None
            time.sleep(min(30, 2 ** fails))


def stage(folder, split, source=raw, span=RANGE):
    started = time.monotonic()
    folder = private(folder) / split
    folder.mkdir(exist_ok=True)
    root = folder.parent
    length, expected = FILES[split]
    done = folder / "verified.json"
    identity = dict(revision=REV, version=VERSION, size=length, raw_sha256=expected, span=span)
    if done.exists():
        result = verified(root, split, span)
        print("already verified", split, result["raw_sha256"], result["rows"])
        return result
    total = collections.Counter()
    pieces = []
    unfinished = b""
    h = hashlib.sha256()
    first_row = 0
    for page, start in enumerate(range(0, length, span)):
        end = min(length, start + span) - 1
        if (shutil.disk_usage(folder).free < 17 * 2**30 or
            sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) + (end - start + 1)*2 > LIMIT):
            raise RuntimeError("private storage guard")
        # Reread the prefix on a mid-file process restart for the full official checksum.
        # Completed pages only need a digest comparison. Never collect the full raw files.
        out = folder / f"{page:04}.gz"
        proof = out.with_suffix(".json")
        old = release(proof) if proof.exists() else None
        tmp = out.with_suffix(".part")
        if old and (old["version"] != VERSION or old["start"] != start or old["end"] != end):
            raise RuntimeError("different staging configuration")
        if old and (not out.exists() or digest(out) != old["filtered"]):
            raise ValueError("cache mismatch")
        pg = hashlib.sha256()
        n = 0
        counts = collections.Counter()
        rows = 0
        with tmp.open("wb") as dst:
            with gzip.GzipFile(filename="", fileobj=dst, mode="wb", compresslevel=2, mtime=0) as stream:
                for b in source(split, start, end):
                    n += len(b)
                    pg.update(b)
                    h.update(b)
                    chunk = (unfinished + b).split(b"\n")
                    unfinished = chunk.pop()
                    if len(unfinished) > MAX_LINE:
                        raise ValueError("unexpected record size")
                    if start + n == length and unfinished:
                        chunk.append(unfinished)
                        unfinished = b""
                    if old:
                        rows += len(chunk)
                        continue
                    for line in chunk:
                        rows += 1
                        record = json.loads(line)
                        status, seq = screen(record.get("messages"))
                        counts[status] += 1
                        if seq is not None:
                            arr = [first_row + rows - 1, seq]
                            stream.write(json.dumps(arr, separators=(",", ":")).encode("ascii") + b"\n")
        assert n == end-start+1
        if old:
            assert old["range_sha256"] == pg.hexdigest() and old["rows"] == rows
            assert old["offset"] == first_row
            counts.update(old["counts"])
            tmp.unlink()
        else:
            tmp.replace(out)
            saved(proof, dict(version=VERSION, start=start, end=end, range_sha256=pg.hexdigest(),
                              rows=rows, offset=first_row, counts=dict(counts), filtered=digest(out)))
        total.update(counts)
        first_row += rows
        pieces.append(digest(proof))
        print(split, page, end+1, first_row, total["accepted"], round(time.monotonic()-started, 1),
              flush=True)
    if unfinished or h.hexdigest() != expected or sum(total.values()) != first_row:
        raise ValueError("official release checksum or row count mismatch")
    saved(done, dict(**identity, rows=first_row, counts=dict(total), pieces=pieces,
                     seconds=round(time.monotonic() - started, 3)))
    return verified(root, split, span)


def verified(root, split, span=RANGE):
    folder = private(root) / split
    row = release(folder / "verified.json")
    assert (row["size"], row["raw_sha256"]) == FILES[split]
    assert row["revision"] == REV and row["version"] == VERSION and row["span"] == span
    n = 0
    counts = collections.Counter()
    assert len(row["pieces"]) == len(range(0, row["size"], span))
    for j, h in enumerate(row["pieces"]):
        p = folder / f"{j:04}.json"
        assert h == digest(p)
        meta = release(p)
        assert meta["start"] == span*j and meta["end"] == min(row["size"], span*(j+1))-1
        assert n == meta["offset"] and digest(p.with_suffix(".gz")) == meta["filtered"]
        n += meta["rows"]
        counts.update(meta["counts"])
    assert n == row["rows"] == sum(counts.values()) and dict(counts) == row["counts"]
    return row


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3 or sys.argv[2] not in (*FILES, "both"):
        raise SystemExit("blueleaf_stream.py PRIVATE {instruction_following,chat,both}")
    for s in FILES if sys.argv[2] == "both" else [sys.argv[2]]:
        report = stage(sys.argv[1], s)
        print(s, report["rows"], report["counts"])
