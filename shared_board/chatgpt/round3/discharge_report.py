"""R3SHIFTR. Keep the same measurements and thresholds across release strengths."""
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from shift_report import read,write,primary,grade
from discharge_cell import TAGS,CODE,OUT,STYLES,SALTS,LAWS,N,selected,scene


def report(tags=TAGS,code=CODE):
    torch.set_num_threads(1)
    root=OUT/code
    table=[]
    interval=[]
    decks={(s,k):scene(s,k) for s in SALTS for k in STYLES}
    for tag in tags:
        meta=read(root/(tag+"_test.json"))
        fit=read(OUT/"R3FLOOD"/(tag+"_fit.json"))
        assert meta["tag"]==tag and meta["model"]==fit["model"] and meta["ended"]>=meta["started"]
        assert len(meta["trials"])==len(decks)
        for (s,k),w in decks.items():
            panel=meta["trials"][f"{s}_{k}"]
            assert panel["proof"]==w.proof()
            record=panel["film"]
            assert set(record)=={a for a in LAWS if selected(a,k)}
            scores={name:grade(w,d) for name,d in record.items()}
            base=np.full(N//2,2/N)
            draws=np.random.default_rng(s+78173).multinomial(N//2,base,2000)
            for law,(vals,raw) in scores.items():
                marker=dict(model=tag[:2],seed=int(tag[-1]),salt=s,style=k,law=law)
                row=dict(marker)
                for alt in LAWS[1:]:
                    key="gain_"+alt
                    if law=="live" and alt in scores:
                        vals[key]=vals["pair_exact"]-scores[alt][0]["pair_exact"]
                    row[key]=""
                for key,v in vals.items():
                    row[key]=float(100*v.mean())
                    lo,hi=np.percentile(100*(draws @ v)/(N//2),(2.5,97.5))
                    interval.append(dict(**marker,measure=key,rate=row[key],low=lo,high=hi))
                for key in ("delay","moves","time","events","pauses"):
                    a=raw[key]
                    keep=a[a>=0]
                    row[key]=float(keep.mean()) if len(keep) else ""
                bars,top=primary(k) if law=="live" else ({},{})
                failed=[a for a,b in bars.items() if row[a]<b]+[a for a,b in top.items() if row[a]>b]
                row.update(primary=int(law=="live"),passed=int(not failed),failed="|".join(failed))
                table.append(row)
                if law=="live":
                    print(tag,s,k,round(row["pair_exact"],2),round(row["arrival"],2),row["failed"])
    if tags==TAGS:
        write(root/"per_panel.csv",table)
        write(root/"intervals.csv",interval)


if __name__=="__main__":
    report()
