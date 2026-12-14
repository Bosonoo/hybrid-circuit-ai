"""B1c synthetic tests. Run after visit_run.py prepare."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from visit_report import LENS,ASK,Hidden,extract,totals,ROOT,load_json,PAIRS
from spatial_book import teacher

def ideal(v):
    raw=[]
    for j,n in enumerate(LENS):
        if j in (0,7):
            sx=v["before" if j==0 else "after"]
            xy=sx["hand"]
        path=np.zeros((n,4))
        path[:,:2]=xy
        tapped=[]
        if j in (3,7):
            goal=v["click" if j==3 else "new"]
            path[:,:2]=sx["xy"][goal]
            path[0,2]=1.
            if j==3:
                path[5:8,3]=1.
                tapped=[goal]
        if j==4:
            pts,signals=teacher(*(np.array([v[k]]) for k in ("i","j","r")))
            path[:232,:2]=pts.reshape(-1,2)*48.+64.
            path[:232,2:]=signals.reshape(-1,2)
            path[232:,:2]=path[231,:2]
        line=v["expected"][ASK.index(j)%2] if j in ASK else "Okay."
        raw.append(dict(reply=line,end=True,start=xy,initial_contact=False,points=path.tolist(),clicked=tapped,future=False))
        xy=path[-1,:2].tolist()
    return raw
if __name__=='__main__':
    with Hidden() as ui:
        for s in "123":
            cs=load_json(ROOT/f"{s}_key.json")
            rows=[extract(v,ideal(v),ui) for v in cs]
            data=dict(cases=cs,rows=rows)
            metrics,g=totals(data)
            assert metrics["yes"]==120 and metrics["pairs"]==60 and metrics["both"]==60 and all(g.values())
            for x in rows[PAIRS:]:
                x["words"][6][1]=False
                x["words"][9][1]=False
            assert totals(data)[0]["pairs"]==0 and not any(totals(data)[1].values())
            for i,delta,k in [(2,3,"extra"),(3,4,"click"),(4,4,"picture"),(7,3,"point")]:
                v=cs[0]
                r=ideal(v)
                if delta==3:
                    r[i]["points"][18][3]=1
                    if i==7:
                        r[i]["clicked"]=[v["new"]]
                else:
                    r[i]["points"][6 if i==3 else 54][3]=0
                    if i==3:r[3]["clicked"]=[v["click"],v["click"]]
                x=extract(v,r,ui)
                assert (x["quiet"][2][1]>0 if k=="extra" else not x[k]["ok"])
            print(s,"perfect visit, paired opposite target, missed end, quiet pressure, double click, extra stroke, and pressed point checked")
