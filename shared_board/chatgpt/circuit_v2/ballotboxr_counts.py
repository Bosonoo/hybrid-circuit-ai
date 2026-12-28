"""BALLOTBOXR. Rebuild per-start outcomes and the intervention retaining every earlier gate."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cuepostr_counts import c,pin,rows,buckets,changed,TRIALS,FORMS

ARMS=("end","mean","focus","guide")


def total(runs,items,curve):
    assert runs
    summary=[];decisions=[];paired=[];controls=[]
    previous=buckets(rows("items","cuepostr"),"seed","arm")
    book=buckets(items,"seed","arm")
    curves=buckets(curve,"seed","arm")
    for (i,),arms in buckets(runs,"seed").items():
        assert [v["arm"]for v in arms]==["before",*ARMS]
        for name in ("source","frozen","test","code","deck"):
            assert len({v[name]for v in arms})==1
        for name in ("first","course","features","order","spans","parity"):
            assert len({v[name]for v in arms[1:]})==1
        base=previous[i,"before"]
        assert len(base)==2976
        by=buckets(base,"panel")
        benchmark=[]
        for row in arms:
            a=row["arm"]
            data=book[i,a]
            assert pin(data)==row["items"]and len(data)==2976
            assert pin(curves[i,a])==row["curve"]
            if a=="before":assert row["adjust"]==row["replay"]==0
            else:assert row["adjust"]==3302 and row["replay"]==10 and curves[i,a][-1]["j"]==640
            for v,w in zip(data,base,strict=True):
                for k in ("panel","j","role"):assert v[k]==w[k]
                assert v["source"]==pin(w)
                if a=="before":assert v["chosen"]==w["chosen"]and v["confidence_ppm"]==w["confidence_ppm"]
                for first in ("","flat_"):
                    assert 0<=v[first+"chosen"]<=4
                    assert v[first+"correct"]==int(v[first+"chosen"]==v["role"])
                    assert v[first+"high"]==v[first+"correct"]*v[first+"confident"]
                    assert abs(v[first+"confidence_ppm"]-800000)<=1 or v[first+"confident"]==int(v[first+"confidence_ppm"]>=800000)
                if a in ("end","mean","before"):
                    assert all(v[k]==v["flat_"+k]for k in ("chosen","confident","high","correct","confidence_ppm"))
            groups=buckets(data,"panel")
            tags=dict(seed=i,arm=a)
            for (name,),panel in groups.items():
                if name.startswith("cross"):continue
                ref=by[name,]
                ranges=[("all",0,len(panel))]if name not in TRIALS else [("seen",0,48),("fresh",48,96)]
                for typ,l,u in ranges:
                    x,y=ref[l:u],panel[l:u]
                    summary.append(dict(**tags,panel=name,deck=typ,n=len(x),
                        **changed(x,y,"correct"),high=sum(v["high"]for v in y),
                        changed=sum(v["chosen"]!=w["chosen"]for v,w in zip(x,y,strict=True)),
                        **{"role"+str(k):sum(v["chosen"]==k for v in y)for k in range(5)}))
            extra=[]
            for k in (*FORMS,*c.extra.KINDS):
                if k=="direct":x,y=groups["ask",][48:],groups["act",][48:]
                else:x,y=groups[k+("1"if k in c.extra.KINDS else "2"),],groups[k+"0",]
                assert len(x)==len(y)==48
                ok=sum(v["high"]*w["high"]for v,w in zip(x,y,strict=True))
                val=dict(**tags,kind=k,pair=ok,negative=sum(v["role"]==1 and v["chosen"]!=1 for v in x),
                    same=sum(v["chosen"]==w["chosen"]for v,w in zip(x,y,strict=True)))
                paired.append(val)
                if k!="direct":extra.append(val)
            def confident(g,k):return sum(r["high"]for r in g[k,][48:])
            ask,act,stop=[confident(groups,v)for v in TRIALS]
            old=changed(by["threader",],groups["threader",],"correct")
            assert len(groups["threader",])==600 and len(groups["earlier",])==264
            flips=sum(v["chosen"]!=w["chosen"]for v,w in zip(by["earlier",],groups["earlier",],strict=True))
            gain=ask-confident(by,"ask")
            errors=sum(v["negative"]for v in extra)
            least=min(v["pair"]for v in extra)
            gate=int(ask>=44 and act>=44 and stop==48 and gain>=10 and old["before"]-old["after"]<=6
                     and old["spoils"]<=6 and flips<=5)
            sizes=[];false_stop=0
            for new in (0,1):
                for z in range(3):
                    series=[groups[f"cross{new}{z}{j}",]for j in range(4)]
                    assert all(len(v)==48 for v in series)
                    both=list(zip(*series,strict=True))
                    left=sum(v["correct"]for u in series[::2]for v in u)
                    right=sum(v["correct"]for u in series[1::2]for v in u)
                    missed=sum(v["role"]==1 and v["chosen"]!=1 for u in series for v in u)
                    bad=sum(v["role"]!=1 and v["chosen"]==1 for u in series for v in u)
                    won=sum(all(v["high"]for v in t)for t in both)
                    raw=sum(all(v["correct"]for v in t)for t in both)
                    full=[int(all(v["high"]for v in t))for t in both]
                    flat=[int(all(v["flat_high"]for v in t))for t in both]
                    repairs=sum(u>v for u,v in zip(full,flat,strict=True))
                    spoils=sum(u<v for u,v in zip(full,flat,strict=True))
                    assert sum(flat)+repairs-spoils==won
                    sizes.append(won);false_stop+=missed
                    controls.append(dict(**tags,novel=new,test=z,first=left,last=right,
                        high=won,raw=raw,flat=sum(flat),repairs=repairs,spoils=spoils,missed=missed,extra=bad))
            if a=="end":benchmark=sizes
            advantage=min(x-y for x,y in zip(sizes[:3],benchmark[:3]))if a in ("mean","focus","guide")else -48
            special=int(min(sizes)>=40 and false_stop==0 and advantage>=12)
            decisions.append(dict(**tags,quartets=sum(sizes),weakest=min(sizes),loss=false_stop,
                advantage=advantage,special=special,ask=ask,act=act,stop=stop,net=gain,**old,flips=flips,
                minimum=least,negative=errors,gate=gate,transfer=int(gate and least>=40 and errors==0 and special)))
    return dict(crosses=controls,summary=summary,pairs=paired,gate=decisions)


def verify():
    table=total(*(list(rows(k,"ballotboxr"))for k in ("runs","items","curve")))
    for k,v in table.items():assert v==list(rows(k,"ballotboxr")),k
    for r in table["gate"]:print("BALLOTBOXR",r)


if __name__=="__main__":verify()
