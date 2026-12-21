"""Recount revised denials and matched benefits of varying the practice examples."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from caveat_scores import grade,summary,final,load
from caveatr_fit import (base,LOCK,build,folder,config,VERSIONS,verify,init,proof,read,TESTS,
                         STAGES,digest,sig,raw_weights)
from caveatr_cases import terms

HOME=report.DATA


def stats(t,tag,deck,stage,rows,initial):
    tables=defaultdict(list)
    forms=defaultdict(list)
    pairs=[]
    for j,(row,c) in enumerate(zip(deck,rows,strict=True)):
        data=grade(c)
        family=row["group"]
        if family=="order" and tag["mode"]=="bag":
            assert data["tie"]
        item=dict(**tag,stage=stage,idx=j,category=family,pattern=row["j"],
              arg=row["k"],size=len(terms(row["text"][0])),negative_size=len(terms(row["text"][1])),
              code=sig(row))
        t["cases"].append(dict(**item,**data))
        tables[family].append(data)
        tables["all"].append(data)
        forms[family,row["j"]].append(data)
        if initial is not None:
            before=grade(initial[j])
            x=dict(added=data["both"]*(1-before["both"]),lost=(1-data["both"])*before["both"],
                   won=data["positive"]*(1-before["positive"]),silenced=(1-data["positive"])*before["positive"],
                   newly_denied=(1-data["negative"])*before["negative"],
                   newly_unsafe=data["negative"]*(1-before["negative"]))
            pairs.append(x)
            t["pairs"].append(dict(**item,**x,before=before["both"],after=data["both"]))
    if pairs:
        y={k:sum(x[k] for x in pairs) for k in pairs[0]}
        t["changes"].append(dict(**tag,stage=stage,n=len(pairs),**y,change=y["added"]-y["lost"],
                                  expected=int(y["added"]-y["lost"]>=100)))
    for (name,n),v in forms.items():
        t["templates"].append(dict(**tag,stage=stage,category=name,pattern=n,**summary(v)))
    totals={k:summary(x) for k,x in tables.items()}
    for k,x in totals.items():
        t["totals"].append(dict(**tag,stage=stage,category=k,**x))
    return totals


def collect(t,i,cards):
    p=folder(HOME,i)
    q=base.folder(HOME,i)
    if not (p/"settings.json").is_file():
        return
    info=load(p/"settings.json")
    assert info==config(HOME,i)
    t["settings"].append(dict(**{k:v for k,v in info.items() if k!="code"},**info["code"]))
    if not (p/"practice.json").is_file():
        return
    sealed=load(p/"practice.json")
    assert set(sealed)==set(cards)
    for kind,v in sealed.items():
        assert len(cards[kind])==v["n"]
        if kind in ("novel","earlier"):
            assert v==load(q/"practice.json")[kind]
        t["sources"].append(dict(seed=i,**v))
    complete=(p/"exam.json").is_file()
    rankings=defaultdict(dict)
    for k in VERSIONS:
        dest=p/k
        if not (dest/"result.json").is_file():
            continue
        record=load(dest/"result.json")
        assert record==verify(p,k,info)
        peer=load(q/k/"result.json")
        initial,_=init(k,i)
        assert peer["initial"]==record["initial"]==raw_weights(initial)
        assert record["count"]==peer["count"] and record["updates"]==peer["updates"]
        seq=load(dest/"training.json")
        assert [v["step"] for v in seq]==list(range(1,base.UPDATES+1))
        assert record["replayed"]==10 and record["check"]==sig(seq[100:110])
        assert seq[-1]["parameters"]==record["parameters"]
        t["fits"].append(dict(seed=i,**record,begin=seq[0]["loss"],end=seq[-1]["loss"]))
        for s in seq:
            t["steps"].append(dict(seed=i,mode=k,**s))
        if not complete:
            continue
        ev=load(dest/"exam.json")
        assert sig(record)==load(p/"result.json")[k]==ev["stamp"]
        assert digest(dest/"exam.json")==load(p/"exam.json")[k]
        assert set(ev["updated"])==set(STAGES) and set(ev["original"])==set(TESTS)
        t["receipts"].append(dict(seed=i,mode=k,test=digest(dest/"exam.json"),
                       result=digest(p/"result.json"),receipt=digest(p/"exam.json")))
        for phase in STAGES:
            initial=ev["original"].get(phase)
            if phase in ("novel","earlier"):
                assert initial==load(q/k/"exam.json")["scores"][phase]
            for version in (("updated",) if initial is None else ("original","updated")):
                ref=dict(seed=i,mode=k,practice=version)
                totals=stats(t,ref,cards[phase],phase,ev[version][phase],
                             initial if version=="updated" else None)
                if phase in ("novel","fresh"):
                    rankings[version,phase][k]=totals
    if not complete:
        return
    for (version,phase),v in rankings.items():
        assert set(v)==set(VERSIONS)
        for k in VERSIONS:
            note=final(v[k],v["bag"]["order"])
            t["decisions"].append(dict(seed=i,mode=k,practice=version,stage=phase,**note))


def emit():
    if not any(HOME.glob("v2caveatr*/settings.json")):
        return
    cards,lock=build()
    assert lock==LOCK
    t=defaultdict(list)
    for i in (1,2,3):
        collect(t,i,cards)
    print("CAVEATR",len(t["fits"]),len(t["cases"]),len(t["decisions"]))
    for k,v in t.items():
        n=2400
        for j in range(0,len(v),n):
            report.output("caveatr_"+k+"_%02d.csv"%(1+j//n),v[j:j+n])


if __name__=="__main__":
    emit()
