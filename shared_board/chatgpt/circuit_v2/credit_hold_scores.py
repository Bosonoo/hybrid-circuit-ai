"""SCRIPTORIUMR. Recheck the unassisted openings, ordinary corrections and earlier work."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import credit_play as page
import scriptorium_hold_scores as reference
import credit_fit as fit
from credit_cases import COURSES,PARENTS,lock
from autograph_cases import N,PANELS,FRESH,lock as earlier
from autograph_scores import verify_words,take,examine as previous,Tokenizer,H


def examine(t,a,i,k,codec):
    p=page.folder(H,a,i,k)
    if not (p/"settings.json").is_file():
        return
    q=take(p/"settings.json")
    assert q["arm"]==a and q["seed"]==i and q["version"]==k and q["seal"]==earlier() and q["snapshot"]==lock()
    assert q["code"]=={s:fit.digest(Path(__file__).with_name(s+".py")) for s in q["code"]}
    assert q["signature"]==fit.signature(fit.code()) and q["earlier"]==fit.signature(page.original.program())
    assert q["audit"]=={s:fit.digest(Path(__file__).with_name(s+".py")) for s in q["audit"]}
    assert q["library"]==fit.signature(page.original.code())
    folder=fit.folder(H,a,i,k)
    proof=take(folder/"approved.json")
    assert proof["flat"]==q["loaded"] and proof["checkpoint"]==q["checkpoint"]
    assert take(folder/"settings.json")["parent"]==q["parent"]
    cfg=fit.signature(q)
    tag=dict(arm=a,seed=i,version=k)
    t["settings"].append(dict(**tag,settings=cfg,model=q["loaded"],parent=q["parent"],fit=q["checkpoint"],
        alphabet=q["alphabet"],params=q["count"],temp=q["temperature"],old=q["earlier"],
        hash=q["signature"],reserved=q["seal"],
        new=q["snapshot"],library=q["library"],**{"audit_"+s:v for s,v in q["audit"].items()},**{"code_"+s:v for s,v in q["code"].items()},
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


def compare(tag,t,panels,parent):
    def count(key):
        return sum(key[p]["totals"]["both_whole"] for p in FRESH)
    for k,run in panels.items():
        if not run:
            continue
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
        row=dict(**tag,version=k,pairs=strength,worst_pp=worst,old_kept=int(worst<=2))
        for p in FRESH:
            trials=run[p]["trials"]
            old_trials=parent[p]["trials"]
            for flag in ("edit","keep","later","valid","success"):
                z=sum(x[flag] for x in trials)
                old=sum(x[flag] for x in old_trials)
                assert len(trials)==len(old_trials)==2*N
                row[p+"_"+flag]=z
                row[p+"_"+flag+"_previous"]=old
        row.update(direct=run["assigned"]["totals"]["success"],own=parent["assigned"]["totals"]["success"])
        row["change"]=sum(row[p+"_edit"] for p in FRESH)
        row["prior_change"]=sum(row[p+"_edit_previous"] for p in FRESH)
        row["change_n"]=2*N*len(FRESH)
        row["edit_loss"]=100*(row["prior_change"]-row["change"])/row["change_n"]
        row["changes_kept"]=int(row["edit_loss"]<=2)
        t["decision"].append(row)


def evidence():
    t=defaultdict(list)
    path=H/"v2books/edition1/alphabet.json"
    assert fit.digest(path)==fit.detached_fit.deck.ALPHABET
    codec=Tokenizer.from_file(str(path))
    for i in (1,2,3):
        for a in PARENTS:
            summary={k:examine(t,a,i,k,codec) for k in COURSES}
            if any(summary.values()):
                parent=previous(defaultdict(list),a,i,"independent",codec)
                if parent:
                    compare(dict(arm=a,seed=i),t,summary,parent)
                    ref=reference.examine(defaultdict(list),a,i,"early",codec)
                    if ref:
                        compare(dict(arm=a,seed=i),t,{"vs_detached":summary["early"]},ref)
    return t


def emit():
    t=evidence()
    for key,records in t.items():
        for idx in range(0,len(records),610):
            report.output("credit_hold_"+key+"_%02d.csv"%(idx//610+1),records[idx:idx+610])
    print("SCRIPTORIUMR earlier",len(t["panels"]),len(t["confirmed"]),len(t["decision"]))


if __name__=="__main__":
    emit()
