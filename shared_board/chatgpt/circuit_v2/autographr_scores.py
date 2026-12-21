"""AUTOGRAPHR. Compare a single midpoint with both fixed endpoints."""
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


import autographr as mix
import autograph_scores as original
from autograph_scores import compare,verify_words


def examine(t,a,i,k,codec):
    p=mix.folder(H,a,i,k)
    if not (p/"settings.json").is_file():
        return
    q=take(p/"settings.json")
    assert q["arm"]==a and q["seed"]==i and q["version"]==k and q["seal"]==lock()
    assert q["code"]=={s:fit.digest(Path(__file__).with_name(s+".py")) for s in q["code"]}
    assert q["signature"]==fit.signature(fit.code()) and q["earlier"]==fit.signature(page.program())
    if k!="fade":
        proof=take(fit.folder(H,a,i,k)/"approved.json")
        assert proof["flat"]==q["full"] and proof["checkpoint"]==q["checkpoint"]
        assert q["parent"]==fit.source(H,a,i)[0]["parent"]
        assert q["alpha"]==mix.MIX and q["loaded"] not in (q["full"],q["parent"])
        assert q["implementation"]==fit.digest(Path(mix.__file__)) and q["played"]==fit.digest(Path(page.__file__))
    else:
        assert fit.source(H,a,i)[0]["parent"]==q["loaded"]
    cfg=fit.signature(q)
    tag=dict(arm=a,seed=i,version=k)
    t["settings"].append(dict(**tag,settings=cfg,model=q["loaded"],parent=q["parent"],fit=q["checkpoint"],
        alpha=q["alpha"],implementation=q["implementation"],played=q["played"],full=q["full"],changed=q["changed"],arithmetic=q["arithmetic"],alphabet=q["alphabet"],params=q["count"],temp=q["temperature"],old=q["earlier"],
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



def paired(t,actor,seed,k,base,trained,mid):
    earlier={}
    worst=0.
    for p in page.OLD:
        n=base[p]["totals"]["n"]
        for field,b in base[p]["totals"].items():
            if field=="n":
                continue
            a=trained[p]["totals"][field]
            c=mid[p]["totals"][field]
            worst=max(worst,100*(b-c)/n)
            earlier[p+"_"+field]=c
            t["matched_old"].append(dict(arm=actor,seed=seed,version=k,panel=p,measure=field,
                total=n,parent=b,full=a,midpoint=c,lost=b-c,recovered=c-a))
    def s(batch,key):
        return sum(batch[p]["totals"][key] for p in FRESH)
    row=dict(arm=actor,seed=seed,version=k,worst=worst)
    for field in ("valid","later","both_recall","both_whole","line","keep","edit","success"):
        for name,v in (("prior",base),("full",trained),("half",mid)):
            row[name+"_"+field]=s(v,field)
    row["retain"]=int(worst<=2. and 5*row["half_later"]>=4*row["full_later"] and
               row["half_both_whole"]>=row["full_both_whole"])
    t["change"].append(row)


def emit():
    t=defaultdict(list)
    if not any(H.glob("v2autographhalf*/settings.json")):
        return
    path=H/"v2books/edition1/alphabet.json"
    assert fit.digest(path)==deck.ALPHABET
    codec=Tokenizer.from_file(str(path))
    for i in (1,2,3):
        for a in PARENTS:
            m={k:examine(t,a,i,k,codec) for k in COURSES}
            if not any(m.values()):
                continue
            b=original.examine(defaultdict(list),a,i,"fade",codec)
            if not b:
                continue
            for k,record in m.items():
                if not record:
                    continue
                full=original.examine(defaultdict(list),a,i,k,codec)
                if full:
                    paired(t,a,i,k,b,full,record)
            if all(m.values()):
                compare(dict(arm=a,seed=i),t,dict(fade=b,**m))
    print("AUTOGRAPHR",len(t["settings"]),len(t["panels"]),len(t["confirmed"]),len(t["change"]))
    for key,records in t.items():
        for idx in range(0,len(records),660):
            report.output("autographr_"+key+"_%02d.csv"%(idx//660+1),records[idx:idx+660])


if __name__=="__main__":
    emit()
