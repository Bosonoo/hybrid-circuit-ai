"""TOPMAST. Match primary and incidental gains and losses to corresponding KEELSON visits."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keelson_counts import PRIMARY,REVISED,SCENES,pin,rows,buckets
ARMS=("natural","soft","gate","bank","register","scramble","support")


def total(runs,items):
    current=buckets(items,"seed","arm","panel")
    past=buckets(list(rows("items","keelson")),"seed","panel")
    prior={v["seed"]:v for v in rows("runs","keelson")}
    stats=[];panels=[];gates=[]
    ledger=buckets(items,"seed")
    for r in runs:
        i=r["seed"]
        assert r["model"]==prior[i]["model"]and r["parent"]==prior[i]["parent"]
        assert r["items"]==pin(ledger[i,])and len(ledger[i,])==1680*len(ARMS)
        by={}
        for a in ARMS:
            hdr=dict(seed=i,arm=a)
            for p in SCENES:
                g=current[i,a,p];b=past[i,p];base=current[i,"natural",p]
                assert len(g)==len(b)==48
                assert [x["j"]for x in g]==[y["j"]for y in b]==list(range(48,96))
                for x,y,v in zip(g,b,base,strict=True):
                    assert (v["initial"],v["later"])==(y["initial"],y["later"])
                    if a=="soft":assert x["later"]==y["soft"]
                    assert x["strict"]==x["initial"]*x["later"]
                    assert x["changed"]==int(x["answer"]!=v["answer"])
                panels.append(dict(**hdr,panel=p,n=48,**{k:sum(x[k]for x in g)for k in (
                      "initial","later","strict","changed","first_gain","last_gain","first_peak","last_peak")}))
            for mode,keys in (("primary",PRIMARY),("revision",REVISED),("all",SCENES)):
                def subset(label):return [v for p in keys for v in current[i,label,p]]
                left=subset("natural");right=subset(a)
                for col in ("initial","later","strict"):
                    changes=list(zip(left,right,strict=True))
                    fixed=sum(x[col]<y[col]for x,y in changes)
                    spoiled=sum(x[col]>y[col]for x,y in changes)
                    was=sum(x[col]for x in left)
                    now=sum(x[col]for x in right)
                    assert was+fixed-spoiled==now
                    def grouped(rows):return [all(x[col]for x in rows[n:n+4])for n in range(0,len(rows),4)]
                    u,v=grouped(left),grouped(right)
                    line=dict(**hdr,scope=mode,measure=col,n=len(left),previous=was,total=now,
                             gained=fixed,lost=spoiled,gain=now-was,base_groups=sum(u),groups=sum(v),
                             repaired=sum(t>s for s,t in zip(u,v)),spoiled=sum(t<s for s,t in zip(u,v)))
                    stats.append(line);by[a,mode,col]=line
        for a in ARMS:
            main=by[a,"primary","later"]
            all0=by[a,"all","initial"];all1=by[a,"all","later"]
            g=by[a,"primary","strict"]
            best=max(by[y,"primary","strict"]["gained"]for y in ("bank","gate","scramble"))
            preserve=all0["lost"]<=2 and all1["lost"]<=2 and g["spoiled"]==0
            current_loss=all0["lost"]+all1["lost"]
            logloss=[sum(by[y,"all",c]["lost"]for c in ("initial","later"))for y in ("bank","gate","scramble")]
            useful=preserve and (i!=1 or main["gained"]>=16)
            gates.append(dict(seed=i,arm=a,earlier=main["previous"],new=main["total"],
                recovered=main["gained"],lost=main["lost"],overall=g["total"],groups=g["groups"],
                primary_gain=g["gained"],spoiled=g["spoiled"],old_lost=all0["lost"],later_lost=all1["lost"],
                advantage=g["gained"]-best,preserve=int(preserve),promising=int(useful),
                prefer=int(a=="register"and useful and (i!=1 or g["gained"]-best>=8)and current_loss<=min(logloss))))
    assert runs
    return dict(panels=panels,comparisons=stats,gate=gates)


def verify():
    t=total(list(rows("runs","topmast")),list(rows("items","topmast")))
    for k,v in t.items():assert list(rows(k,"topmast"))==v
    for x in t["gate"]:
        if x["seed"]==1:print(x)


if __name__=="__main__":verify()
