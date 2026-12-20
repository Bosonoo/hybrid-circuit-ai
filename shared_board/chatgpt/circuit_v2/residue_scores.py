"""Paired analysis of the same words alone and during a real simulated visit."""
from pathlib import Path
import sys
import numpy as np
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))

from stationery_scores import report,signature,exists,choice,cases,digest,FORK,FAMILIES,earlier
from stationery_cases import probes,lock
from stationery_train import LOCK

SOURCES=("media","revision","awning")


def reduce_cases(rows):
    assert len(rows)%3==0
    groups=len(rows)//3
    for j in range(0,len(rows),3):
        tri=rows[j:j+3]
        assert len({x["page"] for x in tri})==1
        assert [x["target"] for x in tri]==[0,1,2]
    cold=sum(x["cold"] for x in rows)
    live=sum(x["live"] for x in rows)
    lost=sum(x["cold"]>x["live"] for x in rows)
    gains=sum(x["cold"]<x["live"] for x in rows)
    assert live-cold==gains-lost
    def complete(key):
        return sum(all(x[key] for x in rows[j:j+3]) for j in range(0,len(rows),3))
    a,b=complete("cold"),complete("live")
    return dict(groups=groups,choices=len(rows),isolated=cold,pending=live,
          changed=sum(x["solo"]!=x["later"] for x in rows),retained=cold-lost,
          losses=lost,gains=gains,net=live-cold,complete_cold=a,complete_live=b,
          trios=b-a,down5=int(live+5<=cold),down10groups=int(b+10<=a))


def panel(t,header,study,folder,control):
    finished=report.read(folder/"complete.json")
    h=signature(report.read(folder/"settings.json"))
    assert finished["head"]==h
    prior=report.read(control/"initial.json")
    cid=signature(report.read(control/"settings.json"))
    if study=="awning":
        assert report.read(folder/"settings.json")["source"]==cid
    else:
        assert h==cid
    assert prior["head"]==cid and len(prior["rows"])==144
    book={}
    labels=probes()
    started=seen=clean=0
    for d in cases():
        i=d["index"]
        key="r"+str(i)
        f=folder/(key+".json")
        assert digest(report.DATA/f)==finished["parts"][key if study=="awning" else str(i)]
        p=report.read(f)
        assert p["index"]==i and p["head"]==h
        if not p["way"]["entered"]:
            assert not p["parts"]
            continue
        started+=1
        correct=earlier(p["way"])[0]
        clean+=correct
        tri=[]
        for j,k in enumerate(FORK[:3]):
            n=i*3+j
            q=prior["rows"][n]
            assert labels[n]["prompt"]==d["requests"][j]
            assert q["intent"]==labels[n]["intent"]==j and q["index"]==n
            item=folder/(key+"_"+k+".json")
            assert p["parts"][k]==digest(report.DATA/item)
            data=report.read(item)
            z=data["nav"]
            assert data["head"]==h and data["key"]==k and data["entry"]==p["entry"]
            assert z["preserved"]==p["preserved"]
            assert q["choice"]==choice(q["levels"]) and z["choice"]==choice(z["levels"])
            row=dict(**header,study=study,page=i,target=j,ready=correct,observed=z["seen"],
                 solo=q["choice"],later=z["choice"],cold=int(q["choice"]==j),live=int(z["choice"]==j),
                 opposed=d["pair"],distance=float(np.abs(np.array(q["levels"])-np.array(z["levels"])).sum()))
            t["pairs"].append(row)
            tri.append(row)
        if all(x["observed"] for x in tri):
            book[i]=tri
            seen+=1
    return book,dict(**header,study=study,starts=48,missed=48-started,entered=started,
                clean=clean,unread=started-seen,**reduce_cases([x for w in book.values() for x in w]))


def emit():
    t=defaultdict(list)
    assert lock()==LOCK
    for f in FAMILIES:
        panels=[]
        for i in (1,2,3):
            tag=f+str(i)
            base=Path("v2stationeryafter"+tag)
            alt=Path("v2stationeryrafter"+tag)
            head=dict(family=f,seed=i)
            by={}
            for study,folder in zip(SOURCES,(base,alt,Path("v2awning"+tag)),strict=True):
                if not exists(folder/"complete.json"):
                    continue
                by[study],record=panel(t,head,study,folder,alt if study=="revision" else base)
                t["panels"].append(record)
                if study=="media":
                    panels.append(record)
            for k in SOURCES[1:]:
                if "media" in by and k in by:
                    keys=sorted(by["media"].keys()&by[k].keys())
                    for a in ("media",k):
                        summary=reduce_cases([x for j in keys for x in by[a][j]])
                        t["shared"].append(dict(**head,pair=k,study=a,**summary))
        if len(panels)==3:
            five=sum(x["down5"] for x in panels)
            ten=sum(x["down10groups"] for x in panels)
            t["decisions"].append(dict(family=f,five=five,ten=ten,expected=int(five>=2),
                                  priority=int(five==3 or ten==3)))
    for k,r in t.items():
        if r:
            report.output("residue_"+k+".csv",r)
    print("RESIDUE",len(t["panels"]),"panels",len(t["decisions"]),"three-seed decisions")


if __name__=="__main__":
    emit()
