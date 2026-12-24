"""SECONDPOSTR. Reconstruct emitted words from the sealed evidence."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import secondpostr_cases as c
import secondpostr_totals as calc
import knotwork_cases as old


def get(p):
    info=report.read(p)
    return info,report.FILES[p.as_posix()]


def file(p):return sha256(p.read_bytes()).hexdigest()


def level(g):
    assert math.isfinite(g)and 0<=g<=1
    return round(g*1000000)


def study(t,i):
    root=report.DATA.resolve()
    p=Path("v2secondpostr"+str(i))
    if not (root/p/"settings.json").is_file():return
    cfg,seal=get(p/"settings.json")
    courses,deck=c.audit(i)
    train=courses['delayed']
    _,terms,codes=old.contacts(root,i)
    assert c.TESTS==calc.ARMS and c.PANEL==calc.PANEL and c.KIND==calc.KINDS
    assert cfg["data"]==c.SIGN(deck)and cfg["training"]==c.SIGN(train)
    for a,course in courses.items():
        assert cfg["training_"+a]==c.SIGN(course)
        assert cfg["words_"+a]==sum(len(c.c.words(s))for r in course for s in r["messages"]+r["questions"])
    original=Path(f"v2secondpost{i}")
    prior,pin=get(original/"settings.json")
    loading,again=get(original/"delayed_replay.json")
    assert cfg["original"]==pin and cfg["old"]==again and prior["data"]==cfg["earlier"]==c.SIGN(deck[:1728])
    assert cfg["lex"]==c.SIGN(terms)and cfg["letters"]==sha256(codes.tobytes()).hexdigest()
    assert cfg["seed"]==i and cfg["schedule"]==c.SIGN(list(c.orders(i)))
    assert all(v==file(Path(__file__).with_name(k+".py")) for k,v in cfg["method"].items())
    parent,source=get(Path(f"v2knotwork{i}")/"recent.json")
    assert parent["learned"]==cfg["bank"]and source==cfg["source"]
    t["settings"].append(dict(**{k:v for k,v in cfg.items()if k!="method"},
                              settings=seal,method=c.SIGN(cfg["method"])))
    for j,z in enumerate(deck):
        target={k+post:terms.index(token)for post,key in (("_old","initial"),("_new","revised"))
                for k,token in zip(c.KIND,z[key],strict=True)}
        t["items"].append(dict(seed=i,j=j,**{k:z[k]for k in ("panel","group","world","role","change","p")},
                     posts=c.SIGN(z["messages"])[:24],asks=c.SIGN(z["questions"])[:24],**target))
    dec={tuple(ids):q for q,ids in enumerate(codes)}
    assert len(dec)==131
    for a in c.TESTS:
        name=a if a in c.ARMS or a=="delayed" else "mixed"
        src=original if name=="delayed"else p
        if not(root/src/(name+".json")).is_file():continue
        rec,key=get(src/(name+".json"))
        assert rec["settings"]==(pin if name=="delayed"else seal) and rec["bank"]==cfg["bank"]and rec["start"]!=rec["final"]
        assert rec["weights"]==file(root/src/(name+".npz"))
        if a in c.ARMS or a=="delayed":
            assert (rec["seed"],rec["arm"],len(rec["steps"]))==(i,a,c.STEPS)
            t["fits"].append(dict(**{k:v for k,v in rec.items()if k!="steps"},receipt=key))
            for q,(ids,s)in enumerate(zip(c.orders(i),rec["steps"],strict=True),1):
                assert s["k"]==q and s["batch"]==c.SIGN(ids)[:20]
                assert math.isfinite(s["teacher"]+s["word"]+s["norm"])
                t["updates"].append(dict(seed=i,arm=a,**s))
        exam=p/(a+"_exam.json")
        replay=p/(a+"_replay.json")
        if not(root/exam).is_file():continue
        first,seal1=get(exam)
        x=first["proof"]
        assert x["settings"]==seal and x["model"]==key and x["arm"]==a and x["seed"]==i
        assert len(x["outputs"])==len(deck)and len(x["review"])==96
        if a=="delayed":
            baseline,ex=get(original/"delayed_exam.json")
            assert loading["exam"]==ex and loading["signature"]==c.SIGN(baseline["proof"])
            assert baseline["proof"]["outputs"]==x["outputs"][:1728]
            assert all(x["review"][k]==v for k,v in baseline["proof"]["review"].items())
        hdr=dict(seed=i,arm=a,model=key,exam=seal1,proof=c.SIGN(x),states=c.SIGN(x["review"]),seconds=first["seconds"])
        if not(root/replay).is_file():
            t["tests"].append(dict(**hdr,replay="",again=-1,verified=0))
            continue
        other,seal2=get(replay)
        assert other["exam"]==seal1 and other["signature"]==hdr["proof"]
        t["tests"].append(dict(**hdr,replay=seal2,again=other["seconds"],verified=1))
        for j,y in enumerate(x["outputs"]):
            ids=[-2 if tie else dec.get(tuple(code),-1)for code,tie in zip(y["words"],y["ties"],strict=True)]
            assert len(y["g"])==len(deck[j]["messages"])
            t["words"].append(dict(seed=i,j=j,arm=a,first=level(y["g"][0]),second=level(y["g"][1]),
                   gap=level(max(y["g"][2:],default=0.)),read=level(sum(y["q"])/3),
                   **dict(zip(c.KIND,ids,strict=True)),record=c.SIGN(y)[:24]))
    calc.decisions(t,i)


def emit():
    t=defaultdict(list)
    for i in (1,2,3):study(t,i)
    for k,v in t.items():
        for j in range(0,len(v),1800):
            report.output("secondpostr_%s_%02d.csv"%(k,j//1800+1),v[j:j+1800])
    print("SECONDPOSTR",len(t["tests"]),t["decision"])


if __name__=="__main__":emit()
