"""CUEPOST. Recount decisions and paired contexts from public rows, CPU and no neural tools."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuepost_cases as c
from switchplate_counts import buckets,changed,pin,rows


def total(runs,items,curve):
    assert runs
    summary=[];decisions=[];paired=[]
    book=buckets(items,"seed","arm")
    curves=buckets(curve,"seed","arm")
    for (i,),arms in buckets(runs,"seed").items():
        assert [v["arm"]for v in arms]==["before","free","anchor"]
        for name in ("source","frozen","test","code","deck"):
            assert len({v[name]for v in arms})==1
        for k in ("course","features","first"):
            assert arms[1][k]==arms[2][k]
        base=book[i,"before"]
        by=buckets(base,"panel")
        for row in arms:
            a=row["arm"]
            data=book[i,a]
            assert pin(data)==row["items"] and len(data)==1824
            assert pin(curves[i,a])==row["curve"]
            if a=="before":assert row["adjust"]==row["replay"]==0
            else:assert row["adjust"]==485 and row["replay"]==10 and curves[i,a][-1]["j"]==640
            for v,w in zip(data,base,strict=True):
                for k in ("line","panel","j","role","position","address","location"):assert v[k]==w[k],k
                assert 0<=v["chosen"]<=4 and v["correct"]==int(v["chosen"]==v["role"])
                assert v["high"]==v["correct"]*v["confident"]
                assert abs(v["confidence_ppm"]-800000)<=1 or v["confident"]==int(v["confidence_ppm"]>=800000)
            for v,(p,n,line,role,t)in zip(data[:1224],c.packets(),strict=True):
                assert (v["line"],v["panel"],v["j"],v["role"],v["position"])==(pin(line),p,n,role,t)
            groups=buckets(data,"panel")
            tags=dict(seed=i,arm=a)
            for (name,),panel in groups.items():
                ref=by[name,]
                ranges=[("all",0,len(panel))]if name not in c.TRIALS else [("seen",0,48),("fresh",48,96)]
                for typ,l,u in ranges:
                    x,y=ref[l:u],panel[l:u]
                    summary.append(dict(**tags,panel=name,deck=typ,n=len(x),
                        **changed(x,y,"correct"),high=sum(v["high"]for v in y),
                        changed=sum(v["chosen"]!=w["chosen"]for v,w in zip(x,y,strict=True)),
                        **{"role"+str(k):sum(v["chosen"]==k for v in y)for k in range(5)}))
            extra=[]
            for k in (*c.FORMS,*c.extra.KINDS):
                if k=="direct":x,y=groups["ask",][48:],groups["act",][48:]
                else:x,y=groups[k+("1"if k in c.extra.KINDS else "2"),],groups[k+"0",]
                assert len(x)==len(y)==48
                ok=sum(v["high"]*w["high"]for v,w in zip(x,y,strict=True))
                val=dict(**tags,kind=k,pair=ok,negative=sum(v["role"]==1 and v["chosen"]!=1 for v in x),
                    same=sum(v["chosen"]==w["chosen"]for v,w in zip(x,y,strict=True)))
                paired.append(val)
                if k!="direct":extra.append(val)
            def confident(g,k):return sum(r["high"]for r in g[k,][48:])
            ask,act,stop=[confident(groups,v)for v in c.TRIALS]
            old=changed(by["threader",],groups["threader",],"correct")
            assert len(groups["threader",])==600 and len(groups["earlier",])==264
            flips=sum(v["chosen"]!=w["chosen"]for v,w in zip(by["earlier",],groups["earlier",],strict=True))
            gain=ask-confident(by,"ask")
            errors=sum(v["negative"]for v in extra)
            least=min(v["pair"]for v in extra)
            gate=int(ask>=44 and act>=44 and stop==48 and gain>=10 and old["before"]-old["after"]<=6
                     and old["spoils"]<=6 and flips<=5)
            decisions.append(dict(**tags,ask=ask,act=act,stop=stop,net=gain,**old,flips=flips,
                minimum=least,negative=errors,gate=gate,transfer=int(gate and least>=40 and errors==0)))
    return dict(summary=summary,pairs=paired,gate=decisions)


def verify():
    table=total(*(list(rows(k,"cuepost"))for k in ("runs","items","curve")))
    for k,v in table.items():assert v==list(rows(k,"cuepost")),k
    for r in table["gate"]:print("CUEPOST",r)


if __name__=="__main__":verify()
