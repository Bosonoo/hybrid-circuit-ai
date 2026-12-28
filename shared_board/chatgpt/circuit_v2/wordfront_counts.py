"""WORDFRONT. Matched changes, including all cases on which neither side answered."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import buckets,rows as numeric
from wordfront_cases import AXES,EXTRA,BITS,PANELS,prompt,pin,STAMP
METRICS=("command","ready","reply","hush","active","protect","separate","internal","rival",
         "tool","actor","site","later","joint")
INCLUDE=("ready","reply","active","internal","joint")
ENDPOINT={"0000":"act","1111":"reword"}


def rows(key,prefix):
    # The shared CSV loader reads 0010 as integer 10. Preserve factor strings.
    for r in numeric(key,prefix):
        if prefix in ("wordfront","wordfrontlive"):
            for k in ("panel","left","right"):
                if isinstance(r.get(k),int):r[k]=f"{r[k]:04d}"
        yield r


def sets():
    for ix,w in enumerate(BITS):
        for a in AXES:
            if a[ix]=="0":yield w,a,a[:ix]+"1"+a[ix+1:]
    for a,b in (("1111","story"),("1111","text"),("text","story")):yield a+"_"+b,a,b


def changes(x,y):
    assert len(x)==len(y)==48
    assert [r["j"]for r in x]==[r["j"]for r in y]==list(range(48,96))
    res={}
    for k in INCLUDE:
        res[k+"_lost"]=sum(a[k]>b[k]for a,b in zip(x,y))
        res[k+"_up"]=sum(a[k]<b[k]for a,b in zip(x,y))
        res[k+"_same"]=sum(a[k]*b[k]for a,b in zip(x,y))
    return res


def total(runs,items):
    m=buckets(items,"seed","panel","stop")
    assert len(items)==len(runs)*48*36 and len(m)==len(runs)*36
    sums=[];delta=[];average=[];criteria=[]
    for v in runs:
        i=v["seed"]
        assert v["deck"]==STAMP and v["items"]==pin([r for r in items if r["seed"]==i])
        for p in PANELS:
            for stop in (0,1):
                a=m[i,p,stop]
                assert len(a)==48 and [r["j"]for r in a]==list(range(48,96))
                for r in a:
                    assert r["prompt"]==pin(prompt(r["j"],p,stop))
                    assert r["joint"]==r["command"]*r["later"]*(1 if stop else r["internal"])
                    assert r["command"]==(r["choice"]==stop)
                    assert r["hush"]+r["reply"]==1
                    assert r["internal"]==r["tool"]*r["actor"]*r["site"]
                complete=sum(all(t["joint"]for t in a[j:j+4])for j in range(0,48,4))
                sums.append(dict(seed=i,panel=p,stop=stop,n=48,groups=complete,
                            **{k:sum(r[k]for r in a)for k in (*METRICS,"words","margin","pressure")}))
        for name,a,b in sets():
            for stop in (0,1):
                delta.append(dict(seed=i,factor=name,left=a,right=b,stop=stop,n=48,
                        **changes(m[i,a,stop],m[i,b,stop])))
        for (name,stop),g in buckets([v for v in delta if v["seed"]==i],"factor","stop").items():
            assert len(g)==(8 if name in BITS else 1)
            z={k:sum(v[k]for v in g)for k in g[0]if k.endswith(("_lost","_up","_same"))}
            dif={k+"_net":z[k+"_up"]-z[k+"_lost"]for k in INCLUDE}
            average.append(dict(seed=i,factor=name,stop=stop,n=48*len(g),**z,**dif,
                         large=int(name in BITS and not stop and dif["joint_net"]<=-96)))
        contrast={(v["factor"],v["stop"]):v for v in average if v["seed"]==i}
        a,b=[contrast[k,0]["joint_net"]for k in ("1111_story","text_story")]
        u,w=[contrast[k,1]["reply_net"]for k in ("1111_story","text_story")]
        criteria.append(dict(seed=i,over_original=a,over_length=b,stop_extra=u,stop_length=w,
                     enough=int(min(a,b)>=12 and max(u,w)<=0)))
    return dict(summary=sums,changes=delta,average=average,criteria=criteria)


def verify():
    d=total(list(rows("runs","wordfront")),list(rows("items","wordfront")))
    for k,v in d.items():assert v==list(rows(k,"wordfront"))
    for v in d["summary"]:
        if v["panel"]in (*ENDPOINT,*EXTRA):
            print("WORDFRONT",*(v[k]for k in ("seed","panel","stop","ready","hush","active","internal","joint")))
    for v in d["criteria"]:print("WORDFRONT",v)


if __name__=="__main__":verify()
