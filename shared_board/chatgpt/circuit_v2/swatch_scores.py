"""Validate and sum the held word contributions against free generation."""
from collections import Counter,defaultdict
from pathlib import Path
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from swatch_run import (layout,sources,FAMILIES,TYPES,FACTORS,FRESH,OLD,LIMIT,
                        NAMES,BATCH,SITES,signature,digest,q)
from quarters_scores import answer,private
from ribbon_port import SheetAlphabet


def inspect(row):
    a,write,stay,selected,power,total=row
    assert 0<=selected<=stay<=1.0001 and stay<=write+.00001 and write<=1.0001
    assert 0<=power<=1.0001 and 0<=total<=stay+.0001
    assert a in range(len(NAMES))
    eligible=a!=0
    if not eligible:
        assert write==0.
    expected=(0 if not eligible else 1 if write<=.5 else 2 if stay<=.5 else
              3 if power<LIMIT or selected<=.5 else 4 if total<=.5 else 5)
    assert a==expected,(row,expected)
    return NAMES[expected]


def influence(ready):
    losses={}
    for i,name in enumerate(FACTORS):
        first=SITES[2+i]
        reverse=SITES[7+i]
        assert first[i]=="1" and reverse[i]=="0"
        a=ready[OLD]-ready[first]
        b=ready[reverse]-ready[FRESH]
        losses[name]=(a,b,(a+b)/2.)
    return losses


def emit():
    data=layout()
    layout_id=signature(data)
    proof={k:signature(v) for k,v in data.items()}
    codec=q.alphabet(report.DATA)
    mask=SheetAlphabet(report.DATA/"v2books/edition1/alphabet.json").mask
    t=defaultdict(list)
    for family in FAMILIES:
        for seed in (1,2,3):
            folder=Path("v2swatch"+family+str(seed))
            if not (report.DATA/folder/"settings.json").is_file():
                continue
            cfg=report.read(folder/"settings.json")
            assert cfg["deck"]==layout_id and cfg["source"]==sources()
            assert (cfg["seed"],cfg["family"])==(seed,family)
            assert cfg["limit"]==LIMIT and cfg["panels"]==list(SITES)
            assert cfg["factors"]==list(FACTORS) and cfg["names"]==list(NAMES) and cfg["block"]==BATCH
            fit=Path("v2weftfit"+family+str(seed))/"result.json"
            assert digest(report.DATA/fit)==cfg["fitting"] and report.read(fit)["weights"]==cfg["weights"]
            root=dict(family=family,seed=seed)
            t["settings"].append(dict(**root,config=signature(cfg),fitting=cfg["fitting"],
                layout=layout_id,batch=BATCH,limit=LIMIT,**cfg["source"],**cfg["weights"]))
            settled=defaultdict(dict)
            for site in SITES:
                p=folder/(site+".json")
                if not (report.DATA/p).exists():
                    continue
                r=report.read(p)
                assert (r["site"],r["stamp"],r["settings"])==(site,proof[site],signature(cfg))
                assert set(r["rows"])==set(TYPES)
                assert 0.<=r["check"]<.0005 and math.isfinite(r["seconds"]) and r["seconds"]>0
                for k,outs in r["rows"].items():
                    head=dict(**root,kind=k)
                    assert len(outs)==192
                    names=[inspect(v) for v in outs]
                    count=Counter(names)
                    settled[k][site]=count["ready"]
                    t["panels"].append(dict(**head,deck="case"+site,n=192,seconds_shared=r["seconds"],
                         test=proof[site],check=r["check"] if site in (OLD,FRESH) else "",
                         **{n:count[n] for n in NAMES}))
                    if site!=FRESH:
                        continue
                    a=Path("v2weft"+k+family+str(seed))
                    if not (report.DATA/a/"main.json").exists():
                        continue
                    info=report.read(a/"settings.json")
                    assert info["origin"]["drive"]==cfg["weights"][k]
                    d,answers=private(a,"main",info)
                    correct=Counter()
                    delta=0.
                    assert len(answers["live"])==len(d["detail"]["contact"])==len(outs)
                    for i,(w,item,mark) in enumerate(zip(data[site],answers["live"],d["detail"]["contact"],strict=True)):
                        ok=answer(item,w["truth"],codec,mask)["correct"]
                        at=names[i]
                        correct[at]+=ok
                        delta=max(delta,abs(mark["prob"]-outs[i][4]))
                        t["traces_"+str(seed)].append(dict(**head,index=i//4,branch=w["branch"],
                          requested=w["read"],first=at,correct=ok,write=outs[i][1],stay=outs[i][2],
                          selected=outs[i][3],power=outs[i][4],total=outs[i][5]))
                    assert delta<.002,delta
                    lost=sum(count[n] for n in NAMES[:3])
                    read=count["address"]+count["weak"]
                    t["agreement"].append(dict(**head,earlier=lost,later=read,first_larger=int(lost>read),
                       ready=count["ready"],right_ready=correct["ready"],wrong_ready=count["ready"]-correct["ready"],
                       other_right=sum(correct.values())-correct["ready"],right=sum(correct.values()),delta=delta,
                       **{n+"_correct":correct[n] for n in NAMES[:-1]}))
            for k,m in settled.items():
                if len(m)!=len(SITES):
                    continue
                losses=influence(m)
                scores=sorted((v[2] for v in losses.values()),reverse=True)
                for name,(a,b,value) in losses.items():
                    t["factors"].append(dict(**root,kind=k,factor=name,ordinary=m[OLD],held=m[FRESH],
                        loss_old=a,loss_new=b,mean=value,leads=int(value==scores[0] and value-scores[1]>=20)))
    print("SWATCH",len(t["panels"]),"panels",len(t["agreement"]),"free answer checks")
    for k,rows in t.items():
        if rows:
            report.output("swatch_"+k+".csv",rows)


if __name__=="__main__":
    emit()
