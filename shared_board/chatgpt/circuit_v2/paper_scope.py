"""Scope map for the manuscript screen. Metadata only, one local repository.

The seven immutable Git objects are the six branch tips at the start of the
study plus the existing V0.2 tag. The V2 branch uses the pre-analysis cutoff.
Use a full repository including all refs. No retrieval, fitting or file scan
outside the public Git objects. Never interpret these rows as experiments.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import csv
from io import StringIO
import re
import subprocess

HERE = Path(__file__).resolve().parent
REFS = {
    "v02": "a3aeb588a1550981de2a03e862c9ee723d93baf2",
    "main": "8d5468f3217c8d84f89c74db463b2c16412d567e",
    "dec12": "bc7a01ed7d931db71712d0cbea4883784cdb3aeb",
    "dec14": "fa50b638ad725ccf2489821f5234febcc1a4012a",
    "hand": "874ce12ea421e9ce18e30a4e34d29fb76ba64bd0",
    "chat": "3b00e633232ba84256217456da3c3c8320e5a10b",
    "v2": "492a6f1653cbeab7e9f7a8db465e4c29f07122b9",
}
PREFIX = "shared_board/chatgpt/circuit_v2/"
TOPICS = {
    "write": r"overwrite|overwrit|bank|memory row|retention|conductance|synapse|plasticity",
    "read": r"retriev|query|queries|attention|readout|margin|softmax|linear program",
    "swap": r"transplant|interchange|patching|swap|exchange|ablation|donor|bypass",
    "rule": r"grok|generalization|generalisation|held out|unseen|transfer|extrapolat",
    "motion": r"cursor|pointer|motion|movement|mouse|hand|velocit|trajectory|reach",
    "device": r"desktop|paint|keyboard|typist|click|press|drag|button|release",
    "vision": r"gaze|optic|visual|contrast|retina|render|percept|occlu|pixel|vision",
    "safety": r"prohibit|withdraw|permission|safety|hazard|refus|unauthor|cancel|veto",
    "time": r"jitter|clock|delay|interval|elapsed|anticipat|timer|latency|millisecond",
    "story": r"story|stories|prose|narrat|novel|writer|character|dialog|plot",
    "number": r"arithmetic|counting|equation|addition|algebra|math|number",
    "education": r"teach|tutor|feedback|correction|lesson|curriculum|rehearsal",
    "control": r"baseline|control|\bgru\b|transformer|counterfactual|random|shuffl",
    "tests": r"replay|reproduc|verification|seed|assert|digest|threshold|registered",
}


def files(sha):
    stream = subprocess.check_output(["git", "ls-tree", "--full-tree", "-rz", sha], cwd=HERE)
    for part in stream.split(b"\0"):
        if not part:
            continue
        header, path = part.split(b"\t", 1)
        _, kind, oid = header.split()
        yield oid.decode(), kind.decode(), path.decode("utf8")


def scan():
    seen, first = defaultdict(set), {}
    report = []
    blobs = set()
    roots = []
    for code, sha in REFS.items():
        records = list(files(sha))
        c = Counter()
        d = set()
        for oid, kind, p in records:
            c[kind] += 1
            if kind != "blob":
                continue
            d.add(oid)
            file = p.split("/")[-1]
            ext = Path(file).suffix.lower()
            c[ext] += 1
            c["inside"] += int(p.startswith(PREFIX))
            if ext == ".md" or file.lower() in ("digest.txt", "readme.txt"):
                seen[oid].add(code)
                first.setdefault(oid, (code, p))
                c["docs"] += 1
        roots.append(dict(snapshot=code, git_object=sha, files=len(records), blobs=c["blob"],
                          other=len(records)-c["blob"], distinct=len(d), py=c[".py"],
                          md=c[".md"], summaries=c["docs"]-c[".md"],
                          csv=c[".csv"], v2_paths=c["inside"]))
        blobs.update(d)
    refs = sorted(first)
    response = subprocess.check_output(["git", "cat-file", "--batch"], cwd=HERE,
                                       input=("".join(v+"\n" for v in refs)).encode())
    index = 0
    for oid in refs:
        line = response.index(b"\n", index)
        h, k, size = response[index:line].split()
        assert h.decode() == oid and k == b"blob"
        body = response[line+1:line+1+int(size)]
        assert len(body) == int(size)
        index = line+2+len(body)
        initial, path = first[oid]
        txt = body.decode("utf8", errors="replace").casefold().replace("_", " ")
        # No document contents are exported. A matching substring is a
        # navigation aid only. A snapshot may contain many versions of a study.
        report.append(dict(first=initial, path=path, blob=oid, size=len(body),
                         versions=len(seen[oid]), **{c: int(c in seen[oid]) for c in REFS},
                         **{c: int(bool(re.search(r"\b(?:"+r+")", txt)))
                            for c, r in TOPICS.items()}))
    assert index == len(response)
    print("distinct file objects", len(blobs), "documents", len(report),
          "multi-snapshot documents", sum(t["versions"] > 1 for t in report))
    print("topics", {k: sum(z[k] for z in report) for k in TOPICS})
    return roots, report


def export(what, records, write):
    buf = StringIO(newline="")
    w = csv.DictWriter(buf, list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    b = buf.getvalue().encode("utf8")
    assert len(b) <= 880000
    p = HERE/"metrics"/("paper_"+what+"_001.csv")
    if write and not p.exists():
        with p.open("xb") as f:
            f.write(b)
    assert p.read_bytes().replace(b"\r\n", b"\n") == b
    print(what, len(records), sha256(b).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    opts = cli.parse_args()
    scope, doc = scan()
    export("scope", scope, opts.write)
    export("documents", doc, opts.write)
