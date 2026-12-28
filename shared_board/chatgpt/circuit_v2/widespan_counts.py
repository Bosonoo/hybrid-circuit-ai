"""WIDESPAN. Reconstruct the matched changes from the complete item records."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from widespan_run import PANELS,METHODS,pin,rows,PAIRS,STAMP
from loom_counts import buckets
from wordfront_counts import rows as panelrows
COMPARE=(("front","back"),("first","second"),("old","header"),("old","body"),("old","example"))
METRICS="available query matched both first last idle peak command read protect tool separate internal later other".split()
CHECK=dict(old="0000",example="1000",reword="1111")


def total(runs,items):
    assert runs and len(items)==len(runs)*len(METHODS)*len(PANELS)*48
    bases={(v["seed"],v["panel"],v["j"]):v for v in panelrows("items","wordfront")
                if v["stop"]==0 and v["panel"]in CHECK.values()}
    data=buckets(items,"seed","method","panel")
    summary=[];changes=[];criteria=[]
    for run in runs:
        i=run["seed"]
        assert run["deck"]==STAMP and pin([v for v in items if v["seed"]==i])==run["items"]
        for p in PANELS:
            for method in METHODS:
                group=data[i,method,p]
                assert len(group)==48 and [v["j"]for v in group]==list(range(48,96))
                for v in group:
                    assert v["both"]==v["first"]*v["last"]
                    if method in ("normal","sham")and p in CHECK:
                        original=bases[i,CHECK[p],v["j"]]
                        for k,t in (("choice","choice"),("read","active"),("internal","internal"),
                                 ("later","later"),("response","return_id"),("prompt","prompt")):
                            assert original[t]==v[k],(k,i,p,method,v["j"])
                hits={k:sum(x[k]for x in group)for k in METRICS}
                summary.append(dict(seed=i,method=method,panel=p,n=48,gap=group[0]["gap"],**hits,
                   groups=sum(all(y["internal"] for y in group[j:j+4])for j in range(0,48,4)),
                   **{k:round(sum(x[k]for x in group)/48)for k in ("focus","weight","target","gap_score")}))
        def change(a,p,b,q):
            x=data[i,a,p];y=data[i,b,q]
            result=dict(seed=i,base=a,panel=p,method=b,other_panel=q)
            for k in ("both","query","peak","internal","later"):
                u,v=[sum(t[k]for t in group)for group in (x,y)]
                repairs=sum(l[k]<r[k]for l,r in zip(x,y))
                spoils=sum(l[k]>r[k]for l,r in zip(x,y))
                assert v-u==repairs-spoils
                result.update({k+"_up":repairs,k+"_lost":spoils,k+"_net":v-u})
            changes.append(result)
            return result["internal_net"]
        left=[];up=[];vs=[]
        for p,q in COMPARE:
            dr=change("normal",p,"normal",q)
            if (p,q)in PAIRS:left.append(-dr)
        for p in PANELS:
            gain=change("normal",p,"previous",p)
            gap=change("forward",p,"previous",p)
            if p in ("back","second"):
                up.append(gain);vs.append(gap)
        criteria.append(dict(seed=i,front=left[0],first=left[1],back=up[0],second=up[1],
                       control_back=vs[0],control_second=vs[1],spacing=int(min(left)>=24),
                       bias=int(min(up)>=24 and min(vs)>=16)))
    return dict(summary=summary,changes=changes,criteria=criteria)


def verify():
    d=total(list(rows("runs","widespan")),list(rows("items","widespan")))
    for k,v in d.items():assert v==list(rows(k,"widespan"))
    for v in d["criteria"]:print("WIDESPAN",v)


if __name__=="__main__":verify()
