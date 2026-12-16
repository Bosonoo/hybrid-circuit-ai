"""R3WAYR. Run the original path and motion grader, plus timing differences."""
from pathlib import Path
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from quiet_cell import CODE,SALTS,laws,TAGS
from way_report import (read,write,stats,OUT,Pairs,paths,STYLES,trip,bars,N,PAIRS)
from way_audit import summary


def grade():
    torch.set_num_threads(1)
    root=OUT/CODE
    rows,intervals,timing=[],[],[]
    worlds={s:Pairs(s) for s in SALTS}
    maps={(s,k):[[(u,paths(u)) for u in w.worlds(k,i)] for i in range(N)]
          for s,w in worlds.items() for k in STYLES}
    for tag in TAGS:
        report=read(root/(tag+"_test.json"))
        body=read(OUT/"R3CANVASR"/(tag+"_test.json"))["models"]
        field=read(OUT/"R3DC"/(tag[0]+"S"+tag[1]+"_fit.json"))["model"]
        assert report["tag"]==tag and report["models"]==dict(**body,field=field)
        assert report["ended"]>=report["started"]
        for s,w in worlds.items():
            doc=report["panels"][str(s)]
            assert doc["proof"]==w.stamp and set(doc["cases"])==set(STYLES)
            for k in STYLES:
                assert set(doc["cases"][k])==set(laws(k))
                scores={law:trip(doc,w,tag,k,law,maps[s,k]) for law in laws(k)}
                if k in ("gate","trade"):
                    previous=scores["original"][1]
                    for law in ("live","global","shells","original"):
                        a=scores[law][1]
                        def total(t):
                            return np.where(t["latency"]<0,256,t["latency"])+np.where(
                                       t["delay"]<0,256,t["delay"])
                        saving=total(previous)-total(a)
                        diff=saving.reshape(2,PAIRS).mean(0)
                        rng=np.random.default_rng(12901+s)
                        batches=rng.choice(diff,(2000,PAIRS),replace=True).mean(1)
                        p,q=np.percentile(batches,[2.5,97.5])
                        timing.append(dict(model=tag[0],seed=int(tag[-1]),salt=s,
                            style=k,law=law,wait=float(total(a).mean()),
                            saved=float(diff.mean()),low=float(p),high=float(q),
                            paired=float(scores[law][0]["pair_shortest"].mean()*100)))
                for law,(vals,raw) in scores.items():
                    mark=dict(model=tag[0],seed=int(tag[-1]),salt=s,style=k,law=law)
                    for alt in laws("gate")[1:]:
                        key="gain_"+alt
                        if law=="live" and alt in scores:
                            vals[key]=vals["pair_shortest"]-scores[alt][0]["pair_shortest"]
                        else:
                            mark[key]=""
                    low,high=bars(k,law)
                    row=stats(vals,mark,low,high,intervals)
                    for name in ("latency","delay","count"):
                        y=raw[name]
                        good=y[y>=0]
                        row[name]=float(good.mean()) if len(good) else ""
                    row.update(required=int(bool(low)))
                    rows.append(row)
                    if low:
                        print(tag,s,k,law,round(row["pair_shortest"],1),round(row["pair_joint"],1),
                              row["failed"],flush=True)
    write(root/"per_panel.csv",rows)
    write(root/"intervals.csv",intervals)
    for row in timing:
        needed=row["style"]=="trade" and row["law"]=="live"
        row.update(required=int(needed),passed=int(not needed or row["saved"]>=4))
    write(root/"timing.csv",timing)
    summary(CODE,SALTS)


if __name__=="__main__":
    grade()
