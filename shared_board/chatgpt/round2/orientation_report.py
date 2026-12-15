"""YX. Recreate held groups and count exact continuations from the public record."""
from pathlib import Path
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from lessons import WORK,HERE,save_json,load_json
from orientation import conversation,SALTS,NAMES,MODES,N,GROUPS,QUIET,EXTRA,ANSWER,symbols
from candidate_path import public

FOLDER = HERE/"results/YX"


def scores(row,want):
    assert row["want"]==list(map(symbols,want.T))
    def status(r,turns):
        assert r["turns"]==turns and 0<=r["ack"]<=N*turns
        for field in ("movement","ink"):
            assert len(r[field])==N and set(r[field])<={"0","1"}
    def number(v):
        return np.array(list(v),dtype=np.int64)
    status(row["before"],49)
    swap = np.arange(N)^1
    data = {}
    for key in MODES:
        answers = []
        assert len(row[key])==5
        for branch,x in zip(EXTRA,row[key],strict=True):
            status(x,1+len(branch))
            choice = number(x["choice"])
            end = number(x["ended"])
            assert choice.shape==end.shape==(N,) and choice.max()<=3 and end.max()<=1
            assert (end[choice!=3]==1).all() and len(x["first"])==6
            for q,y,done in zip(x["first"],choice[:6],end[:6],strict=True):
                assert (ANSWER.index(q) if done and q in ANSWER else 3)==y
            answers.append(choice)
        predicted = np.asarray(answers).T
        correct = predicted==want
        full = correct.all(axis=1)
        donor = (predicted==want[swap]).all(1)
        assert not (full&donor).any()
        groups = full.reshape(-1,6).all(1)
        assert len(groups)==GROUPS
        on = predicted[:,0]!=3
        diff = (predicted[:,0]!=predicted[:,1])&(predicted[:,0]!=predicted[:,2])&(predicted[:,1]!=predicted[:,2])
        consistent = (predicted[:,1]==predicted[:,4])&(predicted[:,2]==predicted[:,3])
        coherent = (predicted!=3).all(1)&diff&consistent
        assert not ((full|donor)&~coherent).any()
        data[key] = dict(exact=correct.sum(0).tolist(),full=int(full.sum()),groups=int(groups.sum()),
                         donor=int(donor.sum()),valid=int(on.sum()),coherent=int(coherent.sum()),
                         pairs=int((full[::2]&full[1::2]).sum()),
                         ended=sum(x["ended"].count("1") for x in row[key]),
                         extra=sum(x["ack"] for x in row[key]),
                         motion=sum(x["movement"].count("1") for x in row[key]),
                         ink=sum(x["ink"].count("1") for x in row[key]))
    s,v,m = [data[k] for k in MODES]
    passes = min(s["exact"])>=.90*N and s["full"]>=.80*N and s["groups"]>=.50*GROUPS
    ok = dict(S=passes,V=passes and v["donor"]>=.75*N and s["full"]-v["full"]>=.50*N and v["exact"][0]>=.90*N,
              M=passes and m["full"]>=.75*N and s["full"]-m["full"]<=.10*N)
    return data,ok


def report(export=False,source="Y1"):
    assert source in ("Y1","Y1R")
    revised = source=="Y1R"
    if export:
        FOLDER.mkdir(exist_ok=True)
    lines = ["YX | Which way are we facing? "+source,
             "S natural. V swap just the word voltage. M swap everything else in the model.",
             "Scores against recipient. Donor requires all five donor answers. Pairs /192.",
             "Intact groups /64 need all 30. Coherent counts five answers consistent with ANY of the six states.",
             "Prefix motion and ink /384 before test, acknowledgements /18816. Five branches in order per protocol.",
             "Branch movement and ink /1920 branches with at least one. Ack counts across all extra messages /3840.",
             "Name mode     0   1   2   3   4  full  donor  coherent  pairs  groups  motion  ink  ack"]
    decisions = {}
    for j,salt in enumerate(SALTS[:1+revised]):
        lines.append("Salt "+str(salt))
        for seed in range(1,4):
            rows,_,want,key,example = conversation(seed,salt)
            del rows
            pair = []
            for arm in "CG":
                name = arm+str(seed)
                path = FOLDER/f"YX_{source}_{name}_{j}_result.json"
                if export:
                    save_json(path,load_json(WORK/path.name),compact=True)
                r = load_json(path)
                assert r["example"]==json_roundtrip(example)
                assert r["name"]==name and r["source"]==source and r["salt"]==salt and r["quiet"]==QUIET==20
                assert r["meta"]==public(source,name,"route")["meta"]
                assert r["meta"]["ended"]<=r["started"]<=r["ended"]
                pair.append(r["meta"])
                z = r["payload"]
                assert z["inputs"]==key
                result,ok = scores(z,want)
                decisions.setdefault(name,[]).append(ok)
                intro = z["before"]
                intro_text = " ".join(str(x) for x in (intro["movement"].count("1"),intro["ink"].count("1"),intro["ack"]))
                lines.append(f"{name} prefix motion ink ack {intro_text} "+key)
                for mode,t in result.items():
                    values = (*t["exact"],t["full"],t["donor"],t["coherent"],t["pairs"],t["groups"],
                              t["motion"],t["ink"],t["extra"])
                    lines.append(f"{name}   {mode}    "+" ".join(f"{x:4d}" for x in values))
            assert pair[0]["practice"]==pair[1]["practice"]
            assert all(abs(pair[0][k]/pair[1][k]-1.)<.01 for k in ("total","trainable"))
    for a in "CG":
        for k in MODES:
            mask = [all(item[k] for item in decisions[a+s]) for s in "123"]
            predict = a=="C" or (revised and k=="S")
            lines.append(a+" "+k+" "+"".join("P" if x else "F" for x in mask)
                         +(" PASS" if all(mask) else " FAIL")+(" RIGHT" if all(mask)==predict else " WRONG"))
    text = "\n".join(lines)+"\n"
    path = FOLDER/("digest.txt" if not revised else "second.txt")
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==text
    print(text)


def json_roundtrip(data):
    import json
    return json.loads(json.dumps(data))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    ap.add_argument("--source",choices=("Y1","Y1R"))
    a = ap.parse_args()
    if a.source:
        report(a.export,a.source)
    else:
        report(a.export)
        if (FOLDER/"second.txt").exists():
            report(False,"Y1R")
