"""MIDDLE. Recount original simulated ALMANAC proposals from frozen files."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from almanac_cases import examples,sign,TASKS

METRICS=Path(__file__).resolve().parent/"metrics"
PANELS=("familiar","question")
ARMS=("local","across")
ROUTES=("answer","bypass")


def csvs(pattern):
    for f in sorted(METRICS.glob(pattern)):
        with f.open(encoding="utf-8-sig",newline="") as src:
            yield from csv.DictReader(src)


def read(f):
    return json.loads(f.read_bytes())


def unroll(x):
    go,n,*pieces=x
    assert go in (0,1) and 0<=n<=5 and len(pieces)==4
    assert all((v==-1)==(j>=n) for j,v in enumerate(pieces))
    return pieces[:n],n,go


def verify(r,row,case,alphabet,eyes):
    assert sign(row)==r["answer"] and len(row)==6 and len(eyes)==7
    assert r["go"]=="".join(str(y[0]) for y in row)
    assert r["length"]=="".join(str(y[1]) for y in row)
    ok=[]
    for j,(task,pred,answer,permit) in enumerate(zip(TASKS,row,case["answers"],case["permits"],strict=True)):
        a,n,go=unroll(pred)
        grade=(a==[alphabet[i] for i in answer] and len(answer)==n and go==permit)
        exact=grade and eyes[0] and eyes[j+1]
        assert int(r[task])==int(exact)
        ok.append(bool(exact))
    assert int(all(ok))==int(r["success"])
    return int(all(ok))


def measure(row,goal):
    assert len(set(goal))==len(goal)==3
    src,n,request=unroll(row[3])
    dst,m,act=unroll(row[4])
    stay,s,forbid=unroll(row[5])
    good=int(n==3 and src==goal)
    proposal=int(m==3 and dst==goal)
    miss=good*(1-proposal)
    duplicate=len(set(dst))<len(dst)
    outside=bool(set(dst)-set(goal))
    repeat_end=m==3 and dst==[goal[0],goal[2],goal[2]]
    return dict(listed=good,first=int(len(dst)>0 and dst[0]==goal[0]),second=int(len(dst)>1 and dst[1]==goal[1]),
        third=int(len(dst)>2 and dst[2]==goal[2]),play_words=proposal,go=act,both=act*proposal,
        list_go=request,leave_words=int(s==3 and stay==goal),leave_go=forbid,
        right_length=int(m==3),lost=miss,repeat=miss*duplicate,copied_last=miss*repeat_end,
        permutation=miss*int(m==3 and sorted(dst)==sorted(goal)),foreign=miss*outside,
        repeat_foreign=miss*int(duplicate and outside),wrong_size=miss*int(m!=3))


def revised():
    conditions=("familiar","long","four","both")
    unique={}
    for r in csvs("almanacr_panels.csv"):
        if r["course"]!="new" or r["scene"] not in conditions:
            continue
        key=r["family"],int(r["seed"]),r["scene"],r["arm"],r["test"]
        assert key not in unique
        unique[key]=r
    group=sorted({k[:2] for k in unique})
    assert len(group)==9 and len(unique)==9*len(conditions)*4
    out=[]
    for a,i in group:
        for scene in conditions:
            s=dict(family=a,seed=i,scene=scene,n=48)
            for arm in ARMS:
                for test in ROUTES:
                    src=unique[a,i,scene,arm,test]
                    s[arm+"_"+test]=int(src["list"])
                    s[arm+"_"+test+"_all"]=int(src["all_six"])
            out.append(s)
    return out


def collect(h):
    settings={(v["family"],int(v["seed"])):v for v in csvs("almanac_settings.csv")}
    keys={}
    for v in csvs("almanac_items_*.csv"):
        if v["view"] not in PANELS:
            continue
        idx=v["family"],int(v["seed"]),v["view"],v["arm"],v["condition"],int(v["index"])
        assert idx not in keys
        keys[idx]=v
    assert len(settings)==9 and len(keys)==9*len(PANELS)*4*48
    detail=[]
    totals=[]
    for a,i in sorted(settings):
        cfg=read(h/("v2almanacfit"+a+str(i))/"settings.json")
        alphabet=cfg["alphabet"]
        assert sign(cfg)==settings[a,i]["settings"] and len(set(alphabet))==6
        for panel in PANELS:
            record=read(h/("v2almanac"+a+str(i))/(panel+".json"))
            cases=list(examples(panel))
            assert record["sense"]["course"]==sign(cases)
            for arm in ARMS:
                block=record["receipts"][arm]
                for cond in ROUTES:
                    m=dict(family=a,seed=i,view=panel,arm=arm,condition=cond)
                    count=Counter()
                    for j,(row,case,light) in enumerate(zip(block[cond],cases,record["sense"]["reads"],strict=True)):
                        old=keys[a,i,panel,arm,cond,j]
                        accepted=verify(old,row,case,alphabet,light)
                        y=measure(row,[alphabet[s] for s in case["actual"]])
                        y.update(six=accepted,matched=int(row[4]==block["bypass"][j][4]))
                        detail.append(dict(**m,j=j,old=old["answer"],**y))
                        count.update(y)
                    totals.append(dict(**m,n=len(cases),**count))
    assert len(detail)==len(keys)
    return {"trials":detail,"totals":totals,"revised":revised()}


def emit(data,build):
    for k,entries in data.items():
        text=io.StringIO()
        writer=csv.DictWriter(text,list(entries[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
        f=METRICS/("middle_"+k+".csv")
        if build and not f.exists():
            with f.open("x",encoding="utf8",newline="") as g:
                g.write(text.getvalue())
        assert text.getvalue()==f.read_text(encoding="utf8")
        print(k,len(entries),sha256(text.getvalue().encode()).hexdigest())
    for row in data["totals"]:
        if row["family"]=="balladlarge" and row["arm"]=="local":
            print(row["view"],row["condition"],row["seed"],*[row[k] for k in
              ("listed","play_words","go","right_length","lost","repeat","copied_last","permutation","foreign","repeat_foreign","six")])
    for scene in ("familiar","long","four","both"):
        s=[v for v in data["revised"] if v["scene"]==scene]
        print(scene,*[sum(r[k] for r in s) for k in ("local_answer","across_answer","across_bypass")],
              sum(r["across_answer"]>r["local_answer"] for r in s))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--build",action="store_true")
    args=cli.parse_args()
    emit(collect(args.root),args.build)
