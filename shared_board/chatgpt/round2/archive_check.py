"""Account for every JSON record in the frozen round-two archive.

Default checks only the public files. Add --compare in the original
environment to compare to every source. Never opens a tensor or image.
No exports. Use python -I -B archive_check.py from the round2 directory.
"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CHECKS = HERE/"checks"
RECEIPTS = CHECKS/"receipts"
OUT = HERE/"results"
SHORT = [a+s for a in "CG" for s in "123"]
ALL = [a+s for a in "CFGP" for s in "123"]


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def records(path):
    with path.open(encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def verify(root):
    covered = {}

    def add(group,source,target=None,kind=""):
        p = Path(source)
        assert not p.is_absolute() and ".." not in p.parts and p.suffix==".json"
        assert p not in covered,p.name
        covered[p] = group
        if target is None:
            return  # An entire report is verified by its own checker below.
        assert HERE in target.resolve().parents and target.is_file()
        data = read(target)
        if root:
            actual = read(root/p)
            if kind=="fit":
                actual.pop("device",None)
            if kind=="sleep":
                for row in actual["rows"]:
                    if "checksum" in row:
                        assert "model_hash" not in row
                        row["model_hash"] = row.pop("checksum")
            assert actual==data,p.name

    for r in records(CHECKS/"result_files.csv"):
        add("scored",Path({"first":"","repeat":"exact"}[r["batch"]])/r["source"])
    for r in records(CHECKS/"examples"/"index.csv"):
        add("sample",r["source"])
    for key,folder,kind in (("fit","","fit"),("fit_repeat","exact","fit"),
                            ("sleep","","sleep"),("sleep_final","two_nights","sleep"),
                            ("examples","","illustration")):
        for f in sorted((RECEIPTS/key).glob("*.json")):
            add(kind,Path(folder)/f.name,f,kind)
    # Sessions and the seven stopped attempts are already in result_files.csv.
    for name in SHORT:
        for prefix in ("B1","B1e"):
            f = f"{prefix}_{name}_action_example.json"
            add("illustration",f,OUT/"B1"/f)
        for part in ("evening","morning"):
            add("visit",f"visits/{name}_{part}_outputs.json")
    for s in "123":
        for part in ("key","evening","morning"):
            add("visit",f"visits/{s}_{part}.json")
        add("reading",f"reading/{s}_inputs.json")
        add("reading",f"reading/{s}_key.json",OUT/"B1f"/f"{s}_key.json")
    for tag in ("DW1","DW1R","PW1","PW1R"):
        add("stream",f"{tag}_after.json")
        for name in (SHORT if tag.startswith("DW") else ALL):
            for part in ("evening","morning"):
                f = f"{tag}_{name}_{part}.json"
                add("restart",f,OUT/tag/f)
            if tag.startswith("DW"):
                f = f"{tag}_{name}_later.json"
                add("other_reader",f,OUT/"DW1R"/f)
            else:
                f = f"PW1R_{tag}_{name}_extra.json"
                add("other_reader",f,(OUT if tag=="PW1R" else CHECKS)/"PW1R"/f)
                f = f"PWN_{tag}_{name}_precise.json"
                add("names",f,OUT/"PWN"/f)
    for name in ALL:
        for study in ("DPA","PWE","PWN"):
            f = f"PVS_{study}_{name}.json"
            add("numerics",f,OUT/"PVS"/f)
    for prefix in ("day","N2f","N2Rn","B1new"):
        for suffix in ("inputs","labels"):
            add("stream",f"{prefix}_{suffix}.json")
    for folder in ("","native"):
        for tag in ("CA1","CW1"):
            add("starts",Path(folder)/f"{tag}_hashes.json")
    for p in ("CA1_C1_pulses.json","exact/CA1R_C1_pulses.json"):
        add("stream",p)
    for p in ("practice.json","panels.json"):
        add("private_digest",p)
    add("setup","checks.json",OUT/"checks.json")
    add("setup","TA_prompts.json",OUT/"TA"/"TA_prompts.json")
    counts = Counter(covered.values())
    assert counts==dict(scored=2946,sample=1734,fit=459,sleep=216,illustration=42,
                        visit=21,reading=6,stream=14,starts=4,restart=72,other_reader=36,
                        names=24,numerics=36,private_digest=2,setup=2),counts
    if root:
        actual = {f.relative_to(root) for f in root.rglob("*.json")}
        assert set(covered)==actual,(len(actual-set(covered)),len(set(covered)-actual))
    for program in ("receipts","result_files","example_index","full_visits","recorded_inputs"):
        flags = ["--compare"] if root and program!="receipts" else []
        subprocess.run([sys.executable,"-I","-B",program+".py",*flags],cwd=HERE,check=True)
    print("Checked",len(covered),"original JSON entries",dict(sorted(counts.items())))
    print("Complete source tree matched." if root else "Only public records checked.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run the checks without Python optimisation.")
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare",action="store_true")
    args = ap.parse_args()
    verify(Path(os.environ["CIRCUIT_WORK"]).resolve() if args.compare else None)
