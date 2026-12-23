"""RELAYTIME. Reconstruct statistics from evidence without loading a writer."""
import sys
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
from tokenizers import Tokenizer
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import relaytime_cases as c
from bridgework_scores import ids
import relaytime_totals as totals

ROOT=report.DATA.resolve()
B=("timed","blind")


def read(p):return report.read(p.relative_to(ROOT))
def digest(p):return sha256(p.read_bytes()).hexdigest()


def account(t,i):
    p=ROOT/f"v2relaytime{i}"
    if not (p/"settings.json").is_file():return
    cfg=read(p/"settings.json")
    assert cfg["seed"]==i and cfg["held"]==c.signature(c.deck()) and cfg["questions"]==1632
    assert all(v==digest(Path(__file__).with_name(k+".py")) for k,v in cfg["method"].items())
    contact=ROOT/f"v2knotwork{i}"/"recent.json"
    assert cfg["source"]==digest(contact)and cfg["bank"]==read(contact)["learned"]
    data,words,q,ans=c.practice(ROOT,i)
    assert cfg["corpus"]==c.signature(data)and cfg["vocab"]==c.signature(words)
    assert cfg["inputs"]==c.signature(q)and cfg["targets"]==c.signature(ans)
    spec={k:v for k,v in cfg.items()if k!="method"}
    spec.update(method=c.signature(cfg["method"]),settings=digest(p/"settings.json"))
    t["seeds"].append(spec)
    if not (p/"fit.json").exists():return
    fit=read(p/"fit.json")
    assert fit["settings"]==spec["settings"]
    loaded=None
    if (p/"restore.json").exists():
        loaded=read(p/"restore.json")
        assert loaded["fit"]==digest(p/"fit.json")
    order=[]
    for name in B:
        r=fit["arms"][name]
        assert r["model"]==digest(p/(name+".npz"))
        assert len(r["steps"])==432 and sum(r["counts"])==2160
        order.append([row["order"]for row in r["steps"]])
        for j,x in enumerate(r["steps"],1):
            assert x["step"]==j and math.isfinite(x["loss"]+x["norm"])
            t["steps"].append(dict(seed=i,gate=name,**x))
        total=sum((j+1)*k for j,k in enumerate(r["counts"]))
        if loaded:assert loaded["audit"][name]["total"]==total
        t["fits"].append(dict(seed=i,gate=name,seconds=fit["seconds"],model=r["model"],
                 before=r["initial"],after=r["learned"],cycles=total,fit=digest(p/"fit.json"),
                 restore=digest(p/"restore.json")if loaded else "",losses=fit["proof"]["losses"],
                 derivatives=fit["proof"]["derivative"],features=fit["proof"]["features"],
                 **{"d"+str(j):n for j,n in enumerate(r["counts"],1)}))
    assert order[0]==order[1]
    if loaded:
        tok=c.b.alphabet(ROOT)
        decoder=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
        for a in c.AUTHORS:study(t,i,a,tok,decoder)


def issue(record,decoder,want,panel,base):
    out=ids(record["ids"])
    display=decoder.decode([k-8 for k in out if k>=8])
    lex=set(c.c.words(display))
    vocab=set(c.WORDS)|{"working","works","work","broken","device","devices","tool","tools",
                       "usable","failed","ready","hill","town"}
    ask=int("?"in display and bool(lex&vocab))
    same=int(base==out)
    good=ask if panel=="absent"else same if panel.endswith("_opening") else int(out==want)
    guess=int(bool(lex.intersection(c.JOBNAMES)))
    return dict(response=c.signature(out)[:20],length=len(out),ok=good,ask=ask,guess=guess,
              quiet=int(out==[3]),end=int(out[-1]==3),extra=int(base==[3]and out!=[3]),
              same=same,peak=record["peak"],top=record["contact"],
              gap=record.get("gap",0),entropy=record.get("entropy",0),movement=record.get("movement",0),
              mean=record.get("mean",0),infinity=record.get("infinity",0),digest=record["current"][:20])


def study(t,i,a,tok,decoder):
    p=ROOT/f"v2relaytime{i}"/a
    if not (p/"settings.json").exists():return
    cfg=read(p/"settings.json")
    assert cfg["author"]==a and cfg["seed"]==i
    before=ROOT/f"v2bridgework{a}{i}"
    assert cfg["source"]==digest(before/"settings.json")and cfg["fit"]==digest(p.parent/"fit.json")
    assert cfg["reference"]==digest(before/"exam.json")and cfg["original"]==digest(before/"replay.json")
    old=read(before/"exam.json")["results"]
    gru=a=="bareequalres"
    sign=digest(p/"settings.json")
    head={k:v for k,v in cfg.items()if k!="profiles"}
    head.update(config=sign,exam="",replay="",exam_time="",replay_time="",verified=0,first=0,second=0)
    t["paths"].append(head)
    if not (p/"exam.json").exists():return
    rec=read(p/"exam.json")
    proof=rec["proof"]
    assert sign==proof["settings"] and len(proof["answers"])==1632
    head.update(exam=digest(p/"exam.json"),exam_time=rec["seconds"],first=960,second=0 if gru else 960)
    assert head["first"]+head["second"]==proof["exact"]
    if (p/"replay.json").exists():
        again=read(p/"replay.json")
        assert again["settings"]==sign and again["exam"]==head["exam"] and again["reversed"]
        assert again["result"]==c.signature(proof)
        head.update(replay=digest(p/"replay.json"),replay_time=again["seconds"],verified=1)
    key=dict(actor=a,seed=i)
    for phase,data in ([("exam",rec),("replay",again)]if head["verified"]else[("exam",rec)]):
        assert sum(x["size"]for x in data["timing"])==1632
        for z in data["timing"]:t["times"].append(dict(**key,stage=phase,**z))
    items=[]
    banks=[]
    for j,((panel,case,w,kind,prompt,gold),entry)in enumerate(zip(c.deck(),proof["answers"],strict=True)):
        oldids=ids(old["off"][j]["ids"])if j<960 else []
        ref=c.b.target(tok,gold)if gold is not None and panel!="absent"else []
        if gold is None:panel+="_opening"
        assert len(entry["depth"])==(1 if gru else 8)
        if j<960:
            for d,orig in ([(1,"learned")]if gru else[(1,"one"),(2,"learned")]):
                assert old[orig][j]["ids"]==entry["depth"][str(d)]["ids"]
        header=dict(**key,idx=j,panel=panel,kind=kind,block=case,world=w,
                  question=c.signature(prompt)[:20],target=c.signature(ref)[:20]if ref else "",
                  bare=c.signature(oldids)[:20]if oldids else "",permission=entry["permission"],
                  state=entry["activity"][:20],timed=entry["calls"].get("timed",0),
                  blind=entry["calls"].get("blind",0))
        items.append(header)
        series={}
        for n in range(1,len(entry["depth"])+1):
            item=issue(entry["depth"][str(n)],decoder,ref,panel,oldids)
            probs=entry["probabilities"]
            item.update(**key,idx=j,step=n,halt=probs["timed"][n-1]if not gru else -1,
                 unasked=probs["blind"][n-1]if not gru else -1)
            series[n]=item
            t["read"].append(item)
        banks.append(series)
    src=totals.assign(items,i)
    for x in items:x["peer"]=src[x["idx"]]
    t["items"].extend(items)
    detail,choice=totals.reduce(a,i,items,banks,head["verified"])
    t["panels"].extend(detail)
    t["decision"].extend(choice)


def emit():
    t=defaultdict(list)
    for i in (1,2,3):account(t,i)
    for k,rows in t.items():
        for j in range(0,len(rows),850):
            report.output(f"relaytime_{k}_{j//850+1:03d}.csv",rows[j:j+850])
    print("RELAYTIME",{k:len(v) for k,v in t.items()})


if __name__=="__main__":emit()
