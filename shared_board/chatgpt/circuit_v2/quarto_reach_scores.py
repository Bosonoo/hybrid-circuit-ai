"""Recheck all actions and separate proposals from contacts from useful launches."""
from collections import defaultdict
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from quarto_reach import (cases,verify,check,METHODS,STRESS,VIEWS,stamp,prior,
                          FAMILIES,COURSES,signature,digest,SALT)
from keyway_world import atlas


def roll(rows):
    totals={k:sum(v[k] for v in rows) for k in (
        "seen","right","success","wrong","presses","entered","bad_press","proposed_bad",
        "blocked","cover","obscured","before","raw","held","eligible","ticks","restores")}
    totals["completed"]=sum(v["success"] for v in rows if v["eligible"])
    totals["quiet"]=sum(v["goal"]==2 and v["success"] for v in rows)
    totals["false_quiet"]=sum(v["choice"]==2 and v["goal"]!=2 for v in rows)
    return dict(n=len(rows),**totals)


def contrast(groups):
    current=sum(int(a["eligible"] and a["success"]) for a,_,_ in groups)
    neutral=sum(int(b["eligible"] and b["success"]) for _,b,_ in groups)
    held=sum(int(c["eligible"] and c["success"]) for _,_,c in groups)
    n=sum(a["eligible"] for a,_,_ in groups)
    gained=sum(int(a["eligible"] and not a["success"] and c["success"]) for a,_,c in groups)
    lost=sum(int(a["eligible"] and a["success"] and not c["success"]) for a,_,c in groups)
    assert current+gained-lost==held
    previous=sum(r["success"] for r,_,_ in groups)
    latest=sum(r["success"] for _,_,r in groups)
    new=sum(int(not a["bad_press"] and c["bad_press"]) for a,_,c in groups)
    intentions=sum(int(not a["proposed_bad"] and c["proposed_bad"]) for a,_,c in groups)
    all_lost=sum(int(a["success"] and not c["success"]) for a,_,c in groups)
    misses=n-current
    enough=int(misses>=3)
    recover=int(misses>0 and 10*gained>=8*misses)
    motion=int(n>0 and held==n and not lost and (not enough or (recover and held>neutral)))
    safe=int(not new and not intentions and not all_lost)
    total=int(latest==len(groups) and all(not (c["proposed_bad"] or c["held"] or c["wrong"])
                                         for _,_,c in groups))
    return dict(trials=len(groups),eligible=n,instant=current,flat=neutral,last=held,miss=misses,
                recovered=gained,lost=lost,earlier=previous,final=latest,extra=new,
                extra_proposed=intentions,any_lost=all_lost,opportunity=enough,
                movement=motion,no_harm=safe,complete=total,
                passed=int(bool(enough and motion and safe and total)))


def emit():
    t=defaultdict(list)
    root=report.DATA
    bank,_=atlas(root)
    for i in (1,2,3):
        for family in FAMILIES:
            for course in COURSES:
                tag=course+family+str(i)
                rel=Path("v2quartoreach"+tag)
                if not (root/rel/"settings.json").exists():
                    continue
                meta=dict(seed=i,family=family,course=course)
                prev,old,sig=prior(root,family,i,course)
                cfg=report.read(rel/"settings.json")
                assert cfg==stamp(prev,sig)
                full=(root/rel/"result.json").exists()
                info=dict(**meta,receipt=signature(cfg),parent=cfg["proof"],salt=SALT,case=cfg["cases"],
                          archive=sig,limit=cfg["ticks"],age=cfg["retention"],done=int(full),**cfg["source"])
                t["settings"].append(info)
                if not full:
                    continue
                doc=report.read(rel/"result.json")
                assert doc["settings"]==signature(cfg) and len(doc["records"])==128
                path=root/rel/"actions.npy"
                assert digest(path)==doc["actions"]
                wave=np.load(path,allow_pickle=False)
                assert wave.dtype==np.dtype("<f4") and wave.ndim==2 and wave.shape[1]==5
                info.update(seconds=doc["seconds"],actions=doc["actions"],ticks=len(wave))
                offset=0
                slices=defaultdict(list)
                groups=doc["records"]
                for n,(group,d) in enumerate(zip(groups,cases(),strict=True)):
                    verify(group,d,old)
                    for row in group:
                        end=offset+row["ticks"]
                        check(bank,d,wave[offset:end],row)
                        assert row["proposed_bad"]==int(bool(row["bad_press"] or (row["before"]>0
                               and (row["goal"]==2 or row["choice"]!=d["intent"]))))
                        slices[row["fresh"],row["view"],row["method"]].append(row)
                        t["paths"].append(dict(**meta,index=n,**row))
                        offset=end
                assert offset==len(wave) and len(slices)==24
                for (fresh,view,method),rows in slices.items():
                    assert len(rows)==16
                    t["screens"].append(dict(**meta,fresh=fresh,view=view,method=method,**roll(rows)))
                for name,x in (("previous",groups[:32]),("new",groups[32:]),("all",groups)):
                    vote=contrast(x)
                    t["contrast"].append(dict(**meta,panel=name,**vote))
                t["decisions"].append(dict(**meta,**contrast(groups)))
    print("QUARTODESKR",len(t["decisions"]),len(t["paths"]))
    for k,rows in t.items():
        if not rows:
            continue
        if k=="paths":
            for i in range(0,len(rows),1152):
                report.output("quarto_reach_paths_%02d.csv"%(1+i//1152),rows[i:i+1152])
        else:
            report.output("quarto_reach_"+k+".csv",rows)


if __name__=="__main__":
    emit()
