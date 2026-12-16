"""R3FOLIOR. Count new and historical heads on the same paired incidents."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from weave_exam import CODE,OLD,TAGS,OUT,read,SALTS,STYLES,Cases
from weave_fit import UPDATES,BATCH,PRACTICE
from folio_report import results,record,decode,pairs,PAIRS,write,N


def report():
    torch.set_num_threads(1)
    table,interval,control=[],[],[]
    root=OUT/CODE
    worlds={(s,k):Cases(s,k) for s in SALTS for k in STYLES}
    fits={tag:read(root/(tag+"_fit.json")) for tag in TAGS}
    for seed in "123":
        cases=[v for tag,v in fits.items() if tag[-1]==seed]
        assert len({x["practice"] for x in cases})==1
        assert cases[0]["conduct"]==cases[1]["conduct"]
        n=[x["parameters"] for x in cases]
        assert max(n)/min(n)<1.01
    for tag,a in fits.items():
        doc=read(root/(tag+"_test.json"))
        ref=tag[0]+"P"+tag[-1]
        previous=read(OUT/OLD/(ref+"_fit.json"))
        assert tag==a["tag"]==doc["tag"] and a["model"]==doc["model"]!=a["initial"]
        assert ref==previous["tag"]==doc["reference"] and previous["model"]==doc["original"]
        for k in ("seed","practice","steps","examples","batch"):
            assert a[k]==previous[k]
        assert a["seed"]==int(tag[-1]) and a["batch"]==BATCH and a["examples"]==PRACTICE
        assert a["steps"]==UPDATES==sum(v["count"] for v in a["curve"])
        for (s,k),w in worlds.items():
            version=doc["panels"][f"{s}_{k}"]
            x=results(version["new"],w)
            old=results(version["old"],w)
            table.append(record(x,tag,s,k,interval))
            table.append(record(old,ref,s,k,interval))
            rows=version["controls"]
            assert set(rows)=={"remove0","remove1","key_only","old_key"}
            last=w.segment(4).numpy()
            y=w.labels().numpy()
            variants={key:pairs((decode(z)==y)[last].reshape(N,-1).mean(1))
                      for key,z in rows.items()}
            delta=x["final"]-old["final"]
            sims=np.random.default_rng(s+8443).choice(delta,(2000,PAIRS)).mean(1)*100.
            lo,hi=np.percentile(sims,[2.5,97.5])
            v=dict(model=tag[:2],seed=int(tag[2]),salt=s,style=k,
                   **{key:100*value.mean() for key,value in variants.items()},
                   difference=100*delta.mean(),low=lo,high=hi)
            control.append(v)
        total=sum(v["passed"] for v in table if v["model"]==tag[:2] and v["seed"]==int(tag[2]))
        print(tag,total,"of",len(worlds))
    write(root/"per_panel.csv",table)
    write(root/"intervals.csv",interval)
    write(root/"controls.csv",control)


if __name__=="__main__":
    report()
