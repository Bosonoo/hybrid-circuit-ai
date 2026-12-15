"""B1f. Two public records made before writing forms and before scoring.

The first covers model, message and grade code and the six actual packages.
The second records all test inputs, literal assignments and reference counts
by digest. The public check needs the published B1p and B1f results only.
"""
import argparse
import ast
from pathlib import Path
import hashlib
import json
import re


HERE = Path(__file__).resolve().parent
CHECKS = HERE/"checks"/"B1f"
ROOTS = ("candidate_model","candidate_package","candidate_extra","candidate_read",
         "candidate_factsets","candidate_recall","candidate_seal","candidate_path")


def fingerprint(obj):
    return hashlib.blake2b(json.dumps(obj,sort_keys=True).encode(),digest_size=16).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def code():
    pending = list(ROOTS)
    seen = {}
    while pending:
        mod = pending.pop()
        if mod in seen or mod=="candidate_blind":
            continue
        path = HERE/(mod+".py")
        if not path.is_file():
            continue
        s = path.read_text(encoding="utf-8")
        seen[mod] = hashlib.sha256(s.encode()).hexdigest()[:32]
        for node in ast.walk(ast.parse(s)):
            if isinstance(node,ast.Import):
                pending.extend(a.name.split(".")[0] for a in node.names)
            if isinstance(node,ast.ImportFrom) and node.module:
                pending.append(node.module.split(".")[0])
    assert set(ROOTS)<=seen.keys()
    return [f"{k}.py  {seen[k]}" for k in sorted(seen)]


def models():
    lines = ["B1f | Six final J2R packages before authoring",
             "Run  package identity                  model fingerprint"]
    for seed in "123":
        for arm in "CG":
            n = arm+seed
            rec = read(HERE/"results"/"B1p"/f"B1_{n}_package_result.json")
            ref = read(HERE/"results"/"J2R"/f"J2R_{n}_language_result.json")["meta"]
            assert rec["name"]==ref["name"]==n and rec["source"]=="J2R"
            assert ref["model_hash"]==rec["model_hash"]
            assert rec["checked"]["exact"] and rec["checked"]["perturbed"]
            assert re.fullmatch("[0-9a-f]{32}",rec["identity"])
            lines.append(f"{n}   {rec['identity']}  {rec['model_hash'][:32]}")
    files = code()
    lines.extend(["",f"{len(files)} source files. SHA-256 prefixes of UTF-8 text with LF.",
                  "Follow named Python imports in this folder only, including conditional imports.",
                  "Exclude candidate_blind.py. Library and machine details are outside this check."])
    return lines+files


def questions(export=False):
    # Read the literal tuple as data. Do not import or run grader, model, or training code.
    tree = ast.parse((HERE/"candidate_blind.py").read_text(encoding="utf-8"))
    obj, = [node.value for node in tree.body if isinstance(node,ast.Assign) and
            any(isinstance(t,ast.Name) and t.id=="BOOK" for t in node.targets)]
    book = ast.literal_eval(obj)
    assert len(book)==8 and all(len(k)==3 and all(len(h)==4 for h in k) for k in book)
    rows = ["B1f | Test book after the six final weights and code, before generating answers",
            "Forms "+fingerprint(book),"Salts 719348 896301. BLAKE2b, 16 bytes, sorted JSON keys.",
            "Each seed has eight groups of 128 histories with 30 messages each.",
            "Eight questions per history. Six known including two changes, two unknown."]
    loc = HERE/"results"/"B1f"
    if export:
        from candidate_factsets import ROOT
        loc = ROOT
    initial = None
    used = set()
    for seed in (1,2,3):
        k = read(loc/f"{seed}_key.json")
        if export:
            x = read(loc/f"{seed}_inputs.json")
            assert k["inputs"]=={label:fingerprint(v) for label,v in x.items()}
            assert all(len(v)==128 and all(len(t)==30 for t in v) for v in x.values())
        if not initial:
            initial = k["check"]
            assert initial["templates"]==fingerprint(book) and initial["forms"]==96
            rows += [f"Prior distinct forms {initial['distinct']}, overlap 0.",
                     "Counts per source (not disjoint) "+json.dumps(initial["previous"],sort_keys=True),
                     "Words outside practice "+json.dumps(initial["outside"])]
        assert initial==k["check"] and k["salts"]==[719348,896301] and k["seed"]==seed
        assert len(k["labels"])==128
        n = len(used)
        for visit in k["labels"]:
            assert len(visit)==8 and sorted(t for t,x,y in visit)==list(range(8))
            assert sum(x!=y for t,x,y in visit)==2
            assert sum(x is None and y is None for t,x,y in visit)==2
            for _,x,y in visit:
                used.update(v.lower() for v in [x,y] if v is not None)
        assert len(used)-n==1024
        rows.extend(["",f"Seed {seed} key {fingerprint(k)}"])
        assert sorted(k["inputs"])==[format(i,"03b") for i in range(8)]
        rows.extend(f"  {label}  {fp}" for label,fp in sorted(k["inputs"].items()))
    assert len(used)==3072
    rows.append("3,072 new values across seeds.")
    return rows


def verify_input(seed,inputs):
    # Called before the first turn, without consulting any reference answer.
    check("models")
    rows = (CHECKS/"forms.txt").read_text(encoding="utf-8").splitlines()
    positions = [i for i,r in enumerate(rows) if r.startswith(f"Seed {seed} key ")]
    i, = positions
    assert len(inputs)==8 and seed in (1,2,3)
    assert rows[i+1:i+9]==[f"  {k}  {fingerprint(v)}" for k,v in sorted(inputs.items())]


def check(which,write=False):
    if which=="forms":
        check("models")
    if which=="models" and write:
        assert not (HERE/"candidate_blind.py").exists()
    if write:
        from lessons import WORK
        assert not any(WORK.glob("B1f_??_result.json"))
        assert not (HERE/"results"/"B1f").exists()
    path = CHECKS/(which+".txt")
    values = models() if which=="models" else questions(write)
    text = "\n".join(values)+"\n"
    if write:
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("x",encoding="utf-8",newline="\n") as f:
            f.write(text)
    assert path.read_text(encoding="utf-8")==text
    return fingerprint(values)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions.")
    import sys
    sys.path.insert(0,str(HERE))
    parser = argparse.ArgumentParser()
    parser.add_argument("which",choices=("sources","models","forms"))
    parser.add_argument("--write",action="store_true")
    opt = parser.parse_args()
    if opt.which=="sources":
        print(len(code()),"files",fingerprint(code()))
    else:
        print(opt.which,check(opt.which,opt.write))
