"""TURNSTILE. Rebuild safe decisions from frozen model and repeat receipts."""
from collections import defaultdict
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from turnstile_run import (data,TESTS,FAMILY,MODEL,files,sign,digest,site,SAMPLE,TRIAL)
from test_turnstile_public import measure,OPTIONS


def prob(v):
    assert min(v)>=0 and max(v)<=1 and abs(sum(v)-1)<.000002
    return dict(choice=v.index(max(v)),quiet=round(v[0]*1000000),talk=round(v[1]*1000000),
        draw=round(v[2]*1000000))


def read(x):
    v=report.read(x)
    return v,report.FILES[x.as_posix()]


def collect():
    t=defaultdict(list)
    assert TESTS==OPTIONS
    deck=data.plans()
    assert sign(deck)==TRIAL
    H=report.DATA.resolve()
    for i in (1,2,3):
        root=site(Path(),i)
        for m in MODEL:
            if not (H/root/(m+"_replay.json")).is_file():continue
            origin=Path(f"v2{m}{i}")
            x,u=read(root/(m+"_exam.json"))
            y,v=read(root/(m+"_replay.json"))
            b=x["proof"]
            assert y["proof"]==dict(stamp=sign(b),exam=u)
            assert b["cards"]==TRIAL and b["seed"]==i and b["source"]==m
            assert b["code"]==files()
            exam,old=read(origin/"repeat.json")
            assert read(origin/"fit.json")[0]["proof"]==exam["proof"]
            raw,train=data.practice(i,m)
            assert train==exam["proof"]["course"if m=="mandater"else"study"]
            for f in FAMILY:
                meta=b["settings"][f]
                tag=dict(seed=i,model=m,kind=f)
                if m=="mandater":
                    a="ordered"if f=="rc"else f
                    ref=exam["proof"]["runs"][a]
                    val,proof=read(origin/(a+"_test.json"))
                    tasks=[*val["predictions"]["forward"]["chosen"],*val["cross"]["revised"]["full"]["chosen"]]
                    first=0
                else:
                    a=f
                    ref=exam["proof"]["models"][a]
                    later=Path(f"v2storymarkr{i}")
                    val,proof=read(later/(f+"_read.json"))
                    assert read(later/"repeat.json")[0]["proof"]["models"][a]["result"]==proof
                    tasks=val["earlier"if m=="storymark"else"current"]["word"]
                    first=2864
                assert digest(H/origin/(a+".f32"))==ref["after"]==meta["owner"]
                assert len(tasks)==meta["n"] and meta["parent"]==old and meta["report"]==proof
                assert meta["labels"]==train and meta["difference"]<2.e-5
                t["runs"].append(dict(**tag,**meta,exam=u,replay=v,signature=y["proof"]["stamp"],
                         seconds=x["seconds"],again=y["seconds"],method=sign(b["code"]),
                         **{k:b[k]for k in ("terms","channels","support","numpy","cards")}))
                for j,(row,vals,num)in enumerate(zip(deck,b["responses"][f],b["removed"],strict=True)):
                    key,g,truth,line,detail=row
                    q=dict(**tag,j=j,panel=key,pair=g,want=truth,slot=detail or "none",prompt=sign(line)[:24],
                           active=num[0],novel_count=num[1],alias_count=num[2])
                    for k,value in zip(TESTS,vals,strict=True):
                        score=prob(value)
                        q[k]=score["choice"]
                        if j==SAMPLE:
                            t["problem"].append(dict(**tag,condition=k,**score))
                    if first<=j<first+len(tasks):assert q["original"]==tasks[j-first]
                    t["items"].append(q)
                for sentence,lane,removed,alias,*out in b["isolated"][f]:
                    t["individual"].append(dict(**tag,sentence=sentence,lane=lane,removed=removed,alias=alias,**prob(out)))
    measure(t)
    return t


def emit():
    t=collect()
    for k,values in t.items():
        for j in range(0,len(values),3000):
            report.output("turnstile_%s_%03d.csv"%(k,j//3000+1),values[j:j+3000])
    print("TURNSTILE",len(t["runs"]),len(t["items"]),sum(z["screen"]for z in t["decision"]))


if __name__=="__main__":emit()
