"""Recompute AUTOGRAPH with the private records. Publish measurements only."""
from collections import defaultdict
from pathlib import Path
import sys
import math
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import autograph_play as page
import autograph_course as deck
import autograph_fit as fit
from autograph_cases import (CONDITIONS,COURSES,PARENTS,STEPS,RESTART,N,NOTES,PANELS,FRESH,MODES,OWNER,
          EVENTS,SEED,DRAWS,kind,LENGTH,LIMIT,signature,lock,rows)
from tokenizers import Tokenizer

H=report.DATA


def take(p,lines=False):
    return report.read(p.relative_to(H),lines=lines)


def inputs(t,i):
    p=deck.folder(H,i)
    if not (p/"settings.json").is_file():
        return False
    meta=take(p/"settings.json")
    assert meta["seed"]==i and meta["course"]==deck.freeze() and meta["lock"]==lock()
    assert meta["episodes"]==STEPS*len(deck.ROWS) and meta["overlap"]==0
    assert set(meta["schedule"])==set(COURSES)
    assert len({v["all_assistant"] for v in meta["schedule"].values()})==1
    for k in COURSES:
        v=meta["schedule"][k]
        assert v["stream"]==fit.digest(p/(k+".u16"))
        assert v["teacher"]>0 and v["padding"]+v["contacts"]==STEPS*deck.TICKS*len(deck.ROWS)
        t["courses"].append(dict(seed=i,version=k,settings=fit.digest(p/"settings.json"),
             scope=lock(),practice=meta["course"],parent=meta["inputs"],audit=meta["audit"],
             count=meta["episodes"],reserved=meta["references"],overlap=0,worlds=meta["worlds"],
             replaced=" ".join(map(str,meta["replaced"])),alphabet=meta["alphabet"],
             **meta["counts"],**{s:val for s,val in v.items() if s!="row_hashes"},
             **{"row"+str(j):val for j,val in enumerate(v["row_hashes"])},
             **{"code_"+s:val for s,val in meta["code"].items()}))
    return True


def phases(t,a,i,k):
    p=fit.folder(H,a,i,k,"home")
    if not p.is_dir():
        return
    tag=dict(arm=a,seed=i,version=k)
    for attempt in sorted(p.iterdir()):
        if not (attempt/"settings.json").exists():
            continue
        reg=take(attempt/"settings.json")
        assert reg["arm"]==a and reg["seed"]==i and reg["version"]==k and reg["held"]==lock()
        assert reg["course"]==deck.freeze() and reg["code"]==fit.code()
        phase=reg["phase"]
        assert attempt.name==phase+str(reg["attempt"])
        what=dict(**tag,phase=phase,attempt=reg["attempt"],receipt=fit.digest(attempt/"settings.json"))
        success=attempt/"verified.json"
        stop=attempt/"stopped.json"
        if not success.exists():
            bad=take(stop) if stop.exists() else {}
            t["runs"].append(dict(**what,status="stopped" if bad else "pending",**bad))
            continue
        assert not stop.exists()
        d=take(success)
        pth=fit.folder(H,a,i,k,phase)
        assert d==take(pth/"approved.json")
        assert d["phase"]==phase and d["attempt"]==reg["attempt"]
        src,_=fit.source(H,a,i)
        _,c=fit.data(H,i,k)
        cfg=take(pth/"settings.json")
        assert cfg==fit.method(H,a,i,k,src,c) and fit.signature(cfg)==d["settings"]
        progress=take(pth/"steps.jsonl",True)
        q=take(pth/"proof.json")
        pre=phase=="pre"
        ck=fit.verify(cfg,progress,q,pre)
        assert fit.digest(pth/"steps.jsonl")==d["steps"] and fit.signature(q)==d["proof"]
        assert ck["sha256"]==d["checkpoint"]==fit.digest(pth/("u%06d.pt"%ck["step"]))
        if not pre:
            ref=fit.folder(H,a,i,k,"pre")
            assert q==take(ref/"proof.json") and progress[0]["model"]==take(ref/"approved.json")["flat"]
        watch=take(attempt/"samples.jsonl",True)
        assert fit.digest(attempt/"samples.jsonl")==d["samples"] and len(watch)==d["checks"]
        assert min(s["disk"] for s in watch)>=12288 and max(s["celsius"] for s in watch)<82
        t["runs"].append(dict(**what,status="verified",updates=d["step"],from_step=progress[0]["step"],
             course=cfg["dataset"],parent=src["parent"],coefficients=src["inherited"],settings=d["settings"],
             proof=d["proof"],signals=q["n"],steps=d["steps"],checkpoint=d["checkpoint"],
             trained=progress[-1]["weights"],resume=ck["flat"],losses=signature(q["losses"]),
             actions=q["decisions"],full_state=q["model_optimizer_state"],rate=progress[-1]["rate"],
             training=progress[-1]["seconds"],peak=progress[-1]["peak"],live=progress[0]["initial_scalars"],
             checks=d["checks"],samples=d["samples"],cooling=d["cooling"],wall=d["wall"],
             hottest=max(r["celsius"] for r in watch),least_disk=min(s["disk"] for s in watch),
             base_lr=cfg["lr"][0],goal_lr=cfg["lr"][1],warm=cfg["warm"],clip=cfg["clip"],
             beta1=cfg["betas"][0],beta2=cfg["betas"][1],decay=cfg["decay"],backend=cfg["backend"],
             batch=cfg["batch"],ticks=cfg["ticks"],salt=cfg["salt"],framework=cfg["framework"],
             **{"code_"+s:v for s,v in cfg["code"].items()}))
        for r in progress:
            if r["kind"]=="train":
                losses={}
                for n,(cost,positions) in zip(("any","linked","brief","end"),r["costs"],strict=True):
                    losses[n+"_sum"]=cost
                    losses[n+"_n"]=int(positions)
                t["steps"].append(dict(**what,step=r["step"],count=r["n"],loss=r["loss"],mean=r["grad"],
                    maximum=r["max_grad"],rate=r["rate"],seconds=r["seconds"],base_lr=r["lr"][0],
                    goal_lr=r["lr"][1],**losses))
            if r["kind"]=="flow":
                t["flow"].append(dict(**what,step=r["step"],base=r["gradients"][0],goal=r["gradients"][1]))


def verify_words(codec,tape,panel):
    assigned=panel=="assigned"
    for k,v in tape.items():
        expected={"opening",*NOTES,*(OWNER if assigned else EVENTS)}
        assert set(v)==expected
        for name,text in v.items():
            n=64 if name=="continue" else LIMIT
            if name=="opening" and not assigned:
                n=LENGTH[kind(panel)]
            assert len(text)==N
            for reply in text:
                ids=reply["ids"]
                assert all(8<=j<4096 for j in ids) and len(ids)<=n
                assert reply["text"]==codec.decode([j-8 for j in ids])
                assert reply["reason"]==("limit" if len(ids)==n else "end")
                assert 0<=reply["blocked"]<=min(n,len(ids)+1)


def examine(t,a,i,k,codec):
    p=page.folder(H,a,i,k)
    if not (p/"settings.json").is_file():
        return
    q=take(p/"settings.json")
    assert q["arm"]==a and q["seed"]==i and q["version"]==k and q["seal"]==lock()
    assert q["code"]=={s:fit.digest(Path(__file__).with_name(s+".py")) for s in q["code"]}
    assert q["signature"]==fit.signature(fit.code()) and q["earlier"]==fit.signature(page.program())
    if k!="fade":
        proof=take(fit.folder(H,a,i,k)/"approved.json")
        assert proof["flat"]==q["loaded"] and proof["checkpoint"]==q["checkpoint"]
    else:
        assert fit.source(H,a,i)[0]["parent"]==q["loaded"]
    cfg=fit.signature(q)
    tag=dict(arm=a,seed=i,version=k)
    t["settings"].append(dict(**tag,settings=cfg,model=q["loaded"],parent=q["parent"],fit=q["checkpoint"],
        alphabet=q["alphabet"],params=q["count"],temp=q["temperature"],old=q["earlier"],
        hash=q["signature"],reserved=q["seal"],**{"code_"+s:v for s,v in q["code"].items()},
        **q["signals"]))
    tables={}
    for part in PANELS+page.OLD:
        f=p/(part+".json")
        if not f.exists():
            return
        row=take(f)
        tape,doc=page.paper(p,part,q)
        assert row==doc
        label=dict(**tag,panel=part)
        proof=dict(receipt=fit.digest(f),words=doc["proof"],seconds=doc["seconds"])
        records=doc["data"]
        tables[part]=records
        if part in PANELS:
            verify_words(codec,tape,part)
            for d,fields in doc["trace"].items():
                t["states"].append(dict(**label,draw=int(d),**fields))
            for s in ("trials","pairs"):
                t[s].extend(dict(**label,**v) for v in records[s])
            t["panels"].append(dict(**label,**proof,**records["totals"]))
        else:
            t["earlier"].append(dict(**label,**proof,**records["totals"]))
            t["earlier_cases"].extend(dict(**label,**r) for r in records["trials"])
    if not (p/"result.json").exists() or not (p/"restart.json").exists():
        return
    assert take(p/"result.json")==page.finalize(p,q)
    checks=take(p/"restart.json")
    assert checks["result"]==fit.digest(p/"result.json") and checks["confirmed"]==len(page.RESTART)*N*5
    assert set(checks["restored"])=={k for k,_,_ in page.RESTART}
    t["confirmed"].append(dict(**tag,source=cfg,proof=checks["result"],replayed=checks["confirmed"],
            **checks["restored"]))
    return tables


def compare(tag,t,panels):
    parent=panels["fade"]
    def count(key):
        return sum(key[p]["totals"]["both_whole"] for p in FRESH)
    for k,run in panels.items():
        worst=0.
        for name in page.OLD:
            a,b=parent[name],run[name]
            for metric,v in a["totals"].items():
                if metric=="n":
                    continue
                assert a["totals"]["n"]==b["totals"]["n"]
                n=a["totals"]["n"]
                ordered=list(zip(a["trials"],b["trials"],strict=True))
                assert n==len(ordered)
                repaired=sum((1-x[metric])*y[metric] for x,y in ordered)
                spoiled=sum(x[metric]*(1-y[metric]) for x,y in ordered)
                w=b["totals"][metric]
                assert v+repaired-spoiled==w
                loss=100*(v-w)/n
                worst=max(worst,loss)
                t["preservation"].append(dict(**tag,version=k,panel=name,metric=metric,
                            n=n,prior=v,after=w,repairs=repaired,lost=spoiled,pp=loss))
        strength=count(run)
        lead=min(strength-count(panels[q]) for q in CONDITIONS if q!=k)
        panels_good=int(all(run[p]["totals"]["passed"] for p in (*FRESH,"assigned")))
        passed=int(k=="independent" and panels_good and worst<=2 and lead>=2)
        t["decision"].append(dict(**tag,version=k,pairs=strength,worst_pp=worst,
              lead=lead,passes=panels_good,qualifies=passed,
              delayed=sum(run[p]["totals"]["later"] for p in FRESH),
              originals=sum(run[p]["totals"]["valid"] for p in FRESH),
              actual=sum(run[p]["totals"]["edit"] for p in FRESH),
              hypothetical=sum(run[p]["totals"]["keep"] for p in FRESH),
              confusion=sum(run[p]["totals"]["misled"] for p in FRESH),
              direct=run["assigned"]["totals"]["success"]))


def emit():
    t=defaultdict(list)
    if not any(H.glob("v2autographdata*/settings.json")):
        return
    path=H/"v2books/edition1/alphabet.json"
    assert fit.digest(path)==deck.ALPHABET
    codec=Tokenizer.from_file(str(path))
    for i in (1,2,3):
        if not inputs(t,i):
            continue
        for a in PARENTS:
            for k in COURSES:
                phases(t,a,i,k)
            summary={k:examine(t,a,i,k,codec) for k in CONDITIONS}
            if all(summary.values()):
                compare(dict(arm=a,seed=i),t,summary)
    print("AUTOGRAPH",len(t["courses"]),len(t["runs"]),len(t["panels"]),len(t["confirmed"]),len(t["decision"]))
    for key,records in t.items():
        for idx in range(0,len(records),720):
            report.output("autograph_"+key+"_%02d.csv"%(idx//720+1),records[idx:idx+720])


if __name__=="__main__":
    emit()
