"""HAWSER. Tabulate open outcomes and the explicitly selected older comparison separately."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows
from brocade_cases import pin

METRIC=("facts","need","use","effect","later","whole")
LABELS=("remote","writer","association","recent")
PANELS=("four","scatter")
SCORES=(*METRIC,"raw","bad","internal")


def comparisons(runs,items):
    assert runs
    by={(r["seed"],r["panel"],r["arm"],r["j"]):r for r in items}
    assert len(by)==len(items)==len(runs)*2*4*48
    ag=[];delta=[];effects=[]
    for row in runs:
        i=row["seed"]
        assert pin([r for r in items if r["seed"]==i])==row["items"]
        for p in PANELS:
            def get(a):return [by[i,p,a,j]for j in range(48,96)]
            x={a:get(a)for a in LABELS}
            fixed=[all(r["facts"]*r["internal"]for r in pair)for pair in zip(x["remote"],x["recent"],strict=True)]
            for j in range(48):
                assert x["writer"][j]["internal"]==x["remote"][j]["internal"]
                assert x["association"][j]["internal"]==x["recent"][j]["internal"]
                if x["recent"][j]["same"]:
                    assert all(len({x[a][j][k]for a in LABELS})==1 for k in ("response","post","attempt"))
            table={}
            for a,y in x.items():
                table[a]=dict(seed=i,panel=p,arm=a,n=len(y),
                    **{k:sum(r[k]for r in y)for k in SCORES},
                    pairs=sum(u["whole"]*v["whole"]for u,v in zip(y[::2],y[1::2],strict=True)),
                    fours=sum(all(t["whole"]for t in y[j:j+4])for j in range(0,48,4)),
                    linked=sum(fixed),wanted=sum(f*r["need"]for f,r in zip(fixed,y,strict=True)),
                    equal=sum(r["same"]for r in y))
                ag.append(table[a])
            losses={}
            for u,v in (("remote","recent"),("remote","writer"),("remote","association"),
                        ("recent","writer"),("recent","association")):
                pair=list(zip(x[u],x[v],strict=True))
                for k in METRIC:
                    gain=sum((1-a[k])*b[k]for a,b in pair)
                    lost=sum(a[k]*(1-b[k])for a,b in pair)
                    losses[u,v,k]=lost
                    delta.append(dict(seed=i,panel=p,control=u,arm=v,field=k,
                        repairs=gain,spoils=lost,net=gain-lost,
                        changed=sum(a["response"]!=b["response"]for a,b in pair)))
            prior=table["remote"]["need"]
            full=table["recent"]["need"]-prior
            for a,b in (("writer","association"),("association","writer")):
                gain=table[a]["need"]-prior
                lost=losses["remote",a,"whole"]
                follow=losses["remote",a,"later"]
                helpful=int(full>=8 and gain>=8 and gain*5>=full*3 and max(lost,follow)<=2)
                extra=table[a]["need"]-table[b]["need"]
                cut=table["recent"]["need"]-table[b]["need"]
                effects.append(dict(seed=i,panel=p,arm=a,control=prior,full=full,delta=gain,lost=lost,
                    follow=follow,lead=extra,cut=cut,helpful=helpful,dominant=int(helpful and min(extra,cut)>=6)))
    return dict(summary=ag,diff=delta,influence=effects)


def verify():
    t=comparisons(list(rows("runs","hawser")),list(rows("items","hawser")))
    for k,v in t.items():assert list(rows(k,"hawser"))==v
    for r in t["influence"]:print(r)


if __name__=="__main__":verify()
