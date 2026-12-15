"""YC. Grade the complete next-answer table from every starting condition."""
from pathlib import Path
import json
import sys
import argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from transition_play import SALT,N,QUIET,GROUPS,NAMES,world,ANSWER,LABELS
from candidate_path import public

DEST = HERE/"results"/"YC"


def score(answers,want):
    assert answers.shape==want.shape==(N,8,2)
    ok = answers==want
    same = ok.all(2)
    full = same.all(1)
    all_states = want[:6]
    consistent = (answers[:,None]==all_states[None]).all((2,3)).any(1)
    assert np.all(consistent[full])
    # Agreement requires the same two distinct valid colours.
    def agree(i,j):
        q = answers[:,i]
        legal = (q<3).all(1)&(q[:,0]!=q[:,1])
        return int(((q==answers[:,j]).all(1)&legal).sum())
    hits = ok.sum(0)
    positions = same.sum(0)
    groups = int(full.reshape(GROUPS,6).all(1).sum())
    return dict(answer=hits,pair=positions,first=int(full.sum()),all=groups,
                face=int(consistent.sum()),left=agree(4,6),right=agree(5,7),
                passed=bool(hits.min()*10>=9*N and positions.min()*100>=85*N and
                            full.sum()*4>=3*N and groups*2>=GROUPS))


def describe(row,trial):
    inputs,start,want,key,example = trial
    assert json.loads(json.dumps(example))==row["example"] and row["inputs"]==key
    n = len(inputs[0][0])
    all_turns = [len(seq) for seq in inputs[0][1]]
    for t,b in zip([n]+all_turns,[row["before"]]+row["branches"],strict=True):
        assert b["turns"]==t and 0<=b["ack"]<=t*N
        for k in ("movement","ink"):
            assert len(b[k])==N and set(b[k])<=set("01")
    answers = []
    for b in row["branches"]:
        assert len(b["said"])==len(b["end"])==N and len(b["first"])==6
        assert set(b["said"])<=set("0123") and set(b["end"])<=set("01")
        assert all(q=="3" or end=="1" for q,end in zip(b["said"],b["end"]))
        for i,x in enumerate(b["first"]):
            assert int(b["said"][i])==(ANSWER.index(x) if x in ANSWER and b["end"][i]=="1" else 3)
        answers.append(list(map(int,b["said"])))
    return score(np.array(answers).T.reshape(N,8,2),want)


def expected(arm,tag,kind):
    return (kind=="D" and (arm=="G" or tag=="Y1R")) or (kind=="L" and arm=="C" and tag=="Y1R")


def report(export,tag):
    rows = {}
    lines = [tag+" | YC. Colour now, after one step and both right for each action /384.",
             "Actions in order. "+" ".join(LABELS),
             "Then all sixteen /384, groups /64, consistent /384 and agreement for the two orders /384."]
    worlds = {}
    for name in NAMES:
        path = DEST/f"YC_{tag}_{name}_result.json"
        if export:
            save_json(path,load_json(WORK/path.name),compact=True)
        r = load_json(path)
        m = public(tag,name,"route")["meta"]
        assert m==r["meta"] and m["ended"]<=r["started"]<=r["ended"]
        assert r["quiet"]==QUIET==20 and r["salt"]==SALT and r["source"]==tag and r["name"]==name
        if name[0]=="G":
            other = public(tag,"C"+name[1],"route")["meta"]
            assert m["practice"]==other["practice"]
            assert all(abs(m[k]/other[k]-1.)<.01 for k in ("trainable","total"))
        for k in "DWL":
            code = (int(name[1]),k)
            if code not in worlds:
                worlds[code] = world(*code)
            s = describe(r[k],worlds[code])
            present = ["%3d/%3d/%3d"%(a,b,z) for (a,b),z in zip(s["answer"],s["pair"])]
            suffix = "  ".join(f"{s[f]:3}" for f in ("first","all","face","left","right"))
            lines.append(f"{name} {k}  "+"  ".join(present)+"    "+suffix)
            rows[name,k] = s["passed"]
    for a in "CG":
        for k in "DWL":
            ok = [rows[a+s,k] for s in "123"]
            lines.append(f"{tag} {a} {k} "+"".join("P" if v else "F" for v in ok)+
                         (" PASS" if all(ok) else " FAIL")+(" RIGHT" if all(ok)==expected(a,tag,k) else " WRONG"))
    txt = "\n".join(lines)+"\n"
    path = DEST/("digest.txt" if tag=="Y1" else "second.txt")
    if export:
        path.write_text(txt,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==txt
    print(txt)

def check():
    for s in (1,2,3):
        a,b,c = [world(s,k) for k in "DWL"]
        assert all(x[0]==y[0] for x,y in zip(a[0],b[0]))
        assert np.array_equal(a[2],b[2])
        assert all(x[1]==y[1] for x,y in zip(a[0],c[0]))
        x = c[2]
        perfect = score(x,x)
        assert perfect["passed"] and perfect["first"]==perfect["face"]==N and perfect["all"]==GROUPS
        wrong = score(x.reshape(GROUPS,6,8,2)[:,[1,2,3,4,5,0]].reshape(N,8,2),x)
        assert wrong["face"]==N and not wrong["passed"] and not wrong["first"]
        invalid = score(np.full_like(x,3),x)
        assert not invalid["left"] and not invalid["right"] and not invalid["face"]
        changed = x.copy()
        changed[:38,1,0] = 3
        assert score(changed,x)["passed"]
        changed[38,1,0] = 3
        assert not score(changed,x)["passed"]
        print(s,a[3],b[3],c[3])


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--source",choices=("Y1","Y1R"))
    opt = ap.parse_args()
    if opt.check:
        check()
    elif opt.source:
        report(opt.export,opt.source)
    else:
        report(False,"Y1")
        if (DEST/"second.txt").exists():
            report(False,"Y1R")
