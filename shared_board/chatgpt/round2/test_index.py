"""Cross-reference the two rounds of experiments. Does not run or change a model.

Default compares the public index. --write replaces only TESTS.md.
--all also runs the public checks with no training inputs or GPU access.
"""
import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit
import seed_index as seeds

BOARD = HERE.parent
INDEX = BOARD/"TESTS.md"
SNAPSHOT = "6071569435d35ba155b45b03435231345525853e"
NOTES = ("https://github.com/Bosonoo/hybrid-circuit-ai/blob/"+SNAPSHOT+
         "/shared_board/chatgpt/LOG.md?plain=1")
STAMP = re.compile(r"20\d\d-\d\d-\d\d \d\d:\d\d(?::\d\d)?")
LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def original_notes():
    # The log grows at the top. Preserve the original line numbers as links.
    log = (BOARD/"LOG.md").read_text(encoding="utf-8")
    tail = log[log.index("## 2026-12-15 21:58:04 UTC"):]
    assert hashlib.blake2b(tail.encode(),digest_size=16).hexdigest()=="41c1901f2602252efbb8aa8c4397bac8"
    entries = {}
    first = 0
    for n,line in enumerate(tail.splitlines(),6):
        if line.startswith("## "):
            first = n
        for plan in re.findall(r"pass_marks_(\w+)\.txt",line):
            assert first and n>=first
            entries[plan] = f"{NOTES}#L{first}-L{n}"
    return entries


def checked(link):
    target,_,anchor = link.partition("#")
    p = (BOARD/target).resolve()
    assert p.is_file() and (HERE in p.parents or seeds.OLD in p.parents),link
    if anchor:
        assert anchor.startswith("L") and 1<=int(anchor[1:])<=len(seeds.lines(p)),link
    return p


def collect():
    table,n,_ = seeds.build()
    current = seeds.REPORT.read_text(encoding="utf-8")
    assert table in current and n==193
    group = None
    plans = {}
    counts = defaultdict(int)
    for line in table.splitlines():
        if line.startswith("### "):
            group = line[4:]
        if not line.startswith("| ["):
            continue
        experiment,methods,measure,scores,decision = line.split(" | ")
        (study,result),(label,plan) = LINK.findall(experiment)
        assert group and label=="plan" and scores and measure and decision
        checked(result)
        path = checked(plan)
        key = path.stem.removeprefix("pass_marks_")
        stamp = STAMP.search(path.read_text(encoding="utf-8")).group()
        old = path.parent==seeds.OLD
        assert old==key.startswith("cg_")
        if old:
            verifier = seeds.OLD/"cg_verify_results.py"
            if key=="cg_archive":
                verifier = HERE/"seed_index.py"
        else:
            # Z1E has its own decision rule in the Z1 experiment.
            verifier = HERE/(audit.SCRIPTS["Z1" if key=="Z1E" else key]+".py")
        scorer = seeds.relative(verifier)
        checked(scorer)
        if key not in plans:
            plans[key] = dict(group=group,plan=plan,time=stamp,score=scorer,methods=[],rows=[])
        data = plans[key]
        assert data["plan"]==plan and data["score"]==scorer
        for name,source in LINK.findall(methods):
            checked(source)
            if source not in data["methods"]:
                data["methods"].append(source)
        data["rows"].append(f"[{study}]({result})")
        counts[group] += 1
    all_plans = {f.stem.removeprefix("pass_marks_") for f in
                 [*HERE.glob("pass_marks_*.txt"),*seeds.OLD.glob("pass_marks_cg*.txt")]}
    assert len(plans)==127 and set(plans)==all_plans and sum(counts.values())==n
    assert set(audit.SCRIPTS)==all_plans-{k for k in plans if k.startswith("cg_")}-{"Z1E"}
    return plans


def build():
    notes = original_notes()
    data = collect()
    assert set(notes)==set(data)
    records = defaultdict(list)
    for key,d in data.items():
        group = d["group"]
        title = key.removeprefix("cg_").replace("_"," ")
        plan = f"[{title}]({d['plan']})"
        time = f"[{d['time'][5:]}]({notes[key]})"
        methods = "<br>".join(f"[{Path(p).stem}]({p})" for p in d["methods"])
        results = "<br>".join(d["rows"])
        verify = f"[{Path(d['score']).stem}]({d['score']})"
        records[group].append(f"| {plan} | {time} | {methods} | {results} | {verify} |")
    intro = """# Test plans, original notes, code and results

[Assumptions and limits](ASSUMPTIONS.md) · [Scores by seed](RESULTS.md#one-line-per-experiment)
· [How to repeat the checks](round2/RUNS.md) · [Full log](LOG.md)

Each of the 127 plans appears once. The 193 measured rows include
controls, fresh samples, repeated fits and software checks. A plan
may cover more than one row. The first round has ten plans and
the second has 117. The order follows the [score index](RESULTS.md).

* **Plan** gives the original question, conditions and decision rule.
* **UTC** gives the first timestamp printed in the plan (month-day,
  2026). It links to the oldest reference to that plan in the
  saved log. The entry can have a different timestamp.
  The recorded times come from the author of each plan.
* **Code** links the methods and tests named in the score index.
  [Commands and dependencies](round2/RUNS.md) give the full sequence.
* **Measurements** links directly to the records used in each row.
  Read the whole report for all conditions and failed predictions.
* **Check** links the public report script. First-round checks test
  consistency of the published observations. The archive row uses
  the public counts. Its original tensor check requires private files.

Z1E was scored in Z1. M1Rf, E1Rf and W1Rf share their parents'
plans. Keep [the failed P2 control](round2/results/PVR/digest.txt)
separate in PW1R and related tests. The [first stopped PWN script](round2/RUNS.md#pwn-including-the-stopped-measurement)
is a reconstruction. The original completed records are available.

## Sections
"""
    out = [intro.rstrip(),""]
    for title,items in records.items():
        slug = re.sub(r"[^\w -]","",title.lower()).replace(" ","-")
        out.append(f"* [{title}](#{slug}) ({len(items)} plans)")
    for title,items in records.items():
        out.extend(["","## "+title,"","| Plan | UTC | Code | Measurements | Check |",
                    "|---|---|---|---|---|",*items])
    return "\n".join(out)+"\n"


def verify_all():
    env = os.environ.copy()
    for name in ("BENCH_ROOT","PVR_RECORDED"):
        env.pop(name,None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    missing = BOARD/"unused-audit-path"
    assert not missing.exists()
    env["CIRCUIT_WORK"] = str(missing)
    checks = [
        (seeds.OLD,"cg_verify_results.py"),
        *[(HERE,s) for s in (
            "archive_check.py","trainer_commands.py","seed_index.py","replay_stop.py",
            "replay_scores_report.py --join","path_answers.py","request_records.py",
            "history.py","candidate_state_map.py","candidate_seal.py forms","audit.py")]]
    for directory,cmd in checks:
        print("Checking",cmd,flush=True)
        subprocess.run([sys.executable,"-I","-B",*cmd.split()],cwd=directory,env=env,check=True)
        assert not missing.exists()
    print("Both rounds checked using the public files.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions for verification.")
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true",help="regenerate TESTS.md")
    mode.add_argument("--all",action="store_true",help="run the public checks for both rounds")
    args = ap.parse_args()
    text = build()
    if args.write:
        INDEX.write_text(text,encoding="utf-8",newline="\n")
    assert INDEX.read_text(encoding="utf-8")==text,"Stale test index"
    print("Verified 127 plans, original notes and source links for 193 rows.",flush=True)
    if args.all:
        verify_all()
