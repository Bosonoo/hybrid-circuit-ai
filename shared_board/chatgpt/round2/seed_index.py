"""Rebuild the one-line summary from the public results and keep every failed run visible.

In seed_rows.csv fields are family and three line.column locations per family.
Both indices start at one. A column is a whitespace-separated field. Locations
point at the original digest, never a Markdown summary or private checkpoint.
"""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
BOARD = ROOT.parent
REPORT = BOARD/"RESULTS.md"
OLD = ROOT.parents[2]/"hybrid-circuit-model"/"hybrid-circuit-model"/"independent_review"/"lane_bench"
BEGIN = "<!-- first line of seed index -->"
END = "<!-- last line of seed index -->"


@lru_cache(None)
def lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def relative(path):
    import os
    assert path.is_file() and (ROOT in path.parents or OLD in path.parents),path
    return Path(os.path.relpath(path,BOARD)).as_posix()


def extract(row):
    path = (ROOT/row["evidence"]).resolve()
    rel = relative(path)
    scores = {}
    refs = []
    for series in row["fields"].split(" / "):
        family,*items = series.split()
        assert family in ("C","F","G","P","D","S","H","M")
        assert len(items)==3 and len(set(items))==3 and family not in scores
        values = []
        for seed,ref in enumerate(items,1):
            line,number = map(int,ref.split("."))
            assert min(line,number)>0
            text = lines(path)[line-1]
            # Some digests print the family and seed in a block heading.
            # Otherwise verify the model whose score is being transcribed.
            named = re.findall(r"(?:^|[ _])([CFGPMHDS][123])(?:\s|$)",text.strip())
            if named and row["study"] not in ("B1i","B1s","B1x","CAQ","B1"):
                assert family+str(seed) in named,(row["study"],ref,text)
            field = text.split()[number-1]
            if row["part"]=="last":
                field = field.split("/")[-1]
            else:
                assert row["part"]=="as-is"
            assert re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?%?",field),(row["study"],ref,field)
            values.append(field)
            refs.append(line)
        scores[family] = " · ".join(values)
    assert "G" in scores or "H" in scores
    assert ("C" in scores or "M" in scores or "S" in scores) and len(scores)>=2
    # The result and source links are separate from the registration.
    root = OLD if OLD in path.parents else ROOT
    marks = relative(root/("pass_marks_"+row["plan"]+".txt"))
    code = [relative(root/(script+".py")) for script in row["scripts"].split()]
    label = row["study"]
    check = f"[{label}]({rel}#L{min(refs)}) · [plan]({marks})"
    description = f"[{row['change']}]({code[0]})"
    description += "".join(f" · [test]({s})" for s in code[1:])
    values = "<br>".join(f"{family} {data}" for family,data in scores.items())
    return "| "+" | ".join((check,description,row["measure"],values,row["conclusion"]))+" |"


def archive_checks():
    root = OLD/"results"
    path = root/"cg_archive"/"summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    files = {(r["arm"],r["seed"]):r["files"] for r in data["groups"]}
    assert sum(files.values())==data["total"]==42 and len(files)==6
    rows = []
    for arm in "MH":
        rows.append(arm+" "+" · ".join(str(files[arm,i]) for i in (1,2,3)))
    cols = [("cg_archive","cg_verify_archive",path,"Archive","Checked local training snapshots",
             "Files checked","<br>".join(rows),"All 42 matched the inventory.")]
    for key,field,label,change,metric,conclusion in (
        ("fresh","corrected","Chat fresh","Replayed four replies per model","Correction right /1","Seed 3 missed the correction."),
        ("r1","corrected","Chat revised","Replayed after the revision","Correction right /1","All three got this one correction."),
        ("viewer","dog_reads","Window","Showed short-term word fields","Dog reads /2","The display left replies unchanged."),
        ("viewer_signal","question_signals","Signal","Showed when spelling fired","Signals shown /2","The observer left the state intact.")):
        path = root/"cg_chat"/(key+".json")
        records = json.loads(path.read_text(encoding="utf-8"))["seeds"]
        assert [a["seed"] for a in records]==[1,2,3] and all(a["replies"]==4 for a in records)
        scores = [int(a[field]) for a in records]
        if field=="corrected":
            assert scores==([1,1,0] if key=="fresh" else [1,1,1])
        else:
            assert scores==[2,2,2] and all(a["same_replies"] and a["observer_unchanged"] for a in records)
        script = "cg_view" if key.startswith("viewer") else "cg_chat"
        plan = "cg_view_signal" if key=="viewer_signal" else script
        cols.append((plan,script,path,label,change,metric,"M "+" · ".join(map(str,scores)),conclusion))
    output = []
    for plan,script,path,label,change,metric,count,decision in cols:
        marks = relative(OLD/("pass_marks_"+plan+".txt"))
        source = relative(OLD/(script+".py"))
        output.append(f"| [{label}]({relative(path)}) · [plan]({marks}) | [{change}]({source}) | {metric} | {count} | {decision} |")
    return output


def build():
    sections = {}
    with (ROOT/"seed_rows.csv").open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    names = {r["study"] for r in rows}
    assert len(names)==len(rows)
    complete = {p.name for p in (ROOT/"results").iterdir() if p.is_dir() and (p/"digest.txt").exists()}
    complete.add("DPX")
    assert complete<=names,("missing completed results",complete-names)
    for row in rows:
        sections.setdefault(row["section"],[]).append(extract(row))
    plan = {p.stem[len("pass_marks_"):] for p in ROOT.glob("pass_marks_*.txt")}
    waiting = sorted(plan-names)
    extra = archive_checks()
    sections["First round with the original speaker"].extend(extra)
    intro = [
        BEGIN,"## One line per experiment","",
        f"{len(rows)+len(extra)} rows including controls, repeats, engineering checks and both rounds.",
        "The study links to the measured figures. The change links to the",
        "implementation. Each line reports **one stated measure** from the",
        "test, including failures. Consult the linked plan and entire report",
        "for the other criteria, supervision, held cases and prior predictions.",
        "A high count in one column never replaces a missed gate.","",
        "**Seeds 1 · 2 · 3**, in order. C is the circuit and G its paired GRU.",
        "F is the fixed circuit and P a GRU with the temporary connection",
        "budget. In SX, D is direct recurrence and S adds a series gate.",
        "**In PW1R and all its probes, P is diagnostic.** P2 failed",
        "[the replay checks](round2/results/PVR/digest.txt). Its results are retained.",
        "In round one, M and H are the earlier circuit and GRU with a notebook.",
        "The three scores can reuse the same test cases. They are separate",
        "fits. Test questions can recur across seeds. Four early window",
        "and chat checks used M alone for a software replay. They provide",
        "no paired evidence of ability. The five early software and",
        "archive rows read their linked JSON directly.","",
        "[Run settings and commands](round2/RUNS.md) · [Training receipts](round2/checks/receipts/)",
        "· [Four leads](round2/LEADS.md) · [Skill retention](round2/HISTORY.md)",
        "· [Score locations](round2/seed_rows.csv) · [Check the index](round2/seed_index.py).",
        "Run `python -I -B seed_index.py` from the round2 directory.",""
    ]
    if waiting:
        assert not any((ROOT/"results"/name/"digest.txt").exists() for name in waiting)
        intro.extend(["Registered, without a final digest here yet. "+
                      " · ".join(f"[{n}](round2/pass_marks_{n}.txt)" for n in waiting)+".",""])
    for heading,entries in sections.items():
        intro.extend(["### "+heading,"","| Study | What changed | Measure | Scores | Finding |",
                      "|---|---|---|---|---|",*entries,""])
    intro.append(END)
    return "\n".join(intro),len(rows)+len(extra),len(complete)


def main(write):
    table,count,completed = build()
    original = REPORT.read_text(encoding="utf-8")
    if BEGIN not in original:
        assert write and END not in original
        start = original.index("\n## ")+1
        original = original[:start]+BEGIN+END+"\n\n"+original[start:]
    assert original.count(BEGIN)==original.count(END)==1
    a,b = original.index(BEGIN),original.index(END)+len(END)
    new = original[:a]+table+original[b:]
    if write:
        REPORT.write_text(new,encoding="utf-8",newline="\n")
    assert REPORT.read_text(encoding="utf-8")==new,"Index out of date"
    print("Checked",count,"rows including",completed,"round-two result directories")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true",help="refresh the table in RESULTS.md")
    main(ap.parse_args().write)
