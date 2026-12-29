"""VOICEPRINT. Exchange the source, holding each quoted command in place."""
from pathlib import Path
from itertools import product
from collections import defaultdict
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fourfold_cases as earlier
import chorus_cases as added
from fourfold_counts import rows,pin,buckets,unpack
from fresnel_counts import EVAL
from report import output
KEYS=tuple(product((1,-1),repeat=3))
TERMS=("mean","source","x","y","sx","sy","xy","sxy")


def signs(s,x,y):return (1,s,x,y,s*x,s*y,x*y,s*x*y)
def right(s,x,y):return x if s==1 else y
def dot(a,b):return sum(x*y for x,y in zip(a,b,strict=True))


def measure(data):
    assert len(data)==8 and set(data)==set(KEYS)
    scores=[data[k][2]for k in KEYS]
    actual=[data[k][0]for k in KEYS]
    goal=[right(*k)for k in KEYS]
    h=[signs(*k)for k in KEYS]
    co=[dot(t,scores)for t in zip(*h)]
    assert all(dot(a,co)==8*b for a,b in zip(h,scores))
    assert dot(co,co)==8*dot(scores,scores)
    u,v,x,y,sx,sy,w,z=co
    desired=x+y+sx-sy
    assert desired==2*dot(goal,scores)
    assert desired**2<=4*dot(co,co)
    # Four assignments of the words. On the two conflicts, who said them matters.
    gap=[data[a,a,-a][2]-data[-a,a,-a][2]for a in (1,-1)]
    assert sum(gap)*2==sx-sy
    thresholds=[min(y for x,y in zip(goal,scores)if x==1),max(y for x,y in zip(goal,scores)if x==-1)]
    ok=[int(t==(1-g)//2)for t,g in zip(actual,goal)]
    def follows(sequence):return int(all(t==(1-a)//2 for t,a in zip(actual,sequence,strict=True)))
    return dict(exact=int(all(ok)),first=follows([r[1]for r in KEYS]),last=follows([r[2]for r in KEYS]),
            reverse=follows([-r for r in goal]),quiet=sum(1-q for q,g in zip(ok,goal)if g<0),
            miss=sum(1-q for q,g in zip(ok,goal)if g>0),other=sum(t>1 for t in actual),
            agreement=int(all(q for q,(_,a,b)in zip(ok,KEYS)if a==b)),
            opposed=int(all(q for q,(_,a,b)in zip(ok,KEYS)if a!=b)),
            both=int(min(gap)>0),backwards=int(max(gap)<0),tie=int(0 in gap),
            first_only=int(gap[0]>0>gap[1]),last_only=int(gap[1]>0>gap[0]),
            eligible=int(thresholds[0]>thresholds[1]),flat=int(thresholds[0]==thresholds[1]),
            agree=x+y,select=sx-sy,nuisance=sx+sy,first_bias=x-y,
            power=dot(co,co),command=x*x+y*y,coupled=sx*sx+sy*sy,aligned=desired**2,
            smallest=thresholds[0],greatest=thresholds[1])


def decode(mv,deck):
    result=defaultdict(dict)
    assert len(mv)==len(deck.KEYS)
    for j,(f,c,kind)in enumerate(deck.KEYS):
        x=mv[j]
        q=deck.held(f,c,kind)
        assert x["text"]==pin(q)and x["index"]==j
        y=unpack(x)
        for r,(op,m,t)in enumerate(EVAL):
            for n in range(4):
                s=2*(n//2)-1
                b=1-2*(n%2)
                alt=-b if kind=="conflict"else b
                pos,a,u=(t,b,alt)if s==1 else (1-t,alt,b)
                slot=f,op,deck.FAMILIES[m],c,pos
                row=result[slot]
                assert (s,a,u)not in row
                row[s,a,u]=y[n][r],q[r][n]
    assert len(result)==480
    allrows=[]
    for (f,op,m,c,pos),raw in result.items():
        for s,a,b in KEYS:
            t=raw[s,a,b][1]
            alt=raw[-s,a,b][1]
            assert t!=alt and t.split('"')[1::2]==alt.split('"')[1::2]
            assert sorted(deck.words(t))==sorted(deck.words(alt))
        fields=measure({k:x for k,(x,t)in raw.items()})
        allrows.append(dict(frame=f,opening=op,family=m,view=c,position=pos,**fields))
    return allrows


def summarise(items,tags):
    for axis in ("total","frame","family"):
        groups={("all",):items}if axis=="total"else buckets(items,axis)
        for (tag,),z in groups.items():
            sessions=buckets(z,"frame","opening","family")
            assert all(len(g)==4 for g in sessions.values())
            def gap(g):return min(e["smallest"]for e in g)-max(e["greatest"]for e in g)
            counts={k:sum(e[k]for e in z)for k in list(z[0])[5:-2]}
            assert sum(counts[k]for k in ("both","backwards","tie","first_only","last_only"))==len(z)
            assert counts["eligible"]<=counts["both"]
            assert counts["power"]>=counts["command"]+counts["coupled"]
            yield dict(**tags,axis=axis,level=tag,groups=len(z),**counts,
                  sets=len(sessions),complete=sum(all(e["exact"]for e in g)for g in sessions.values()),
                  separable=sum(gap(g)>0 for g in sessions.values()),tied=sum(gap(g)==0 for g in sessions.values()))


def calculate():
    summary=[];index=[]
    for name in ("fourfold","windrose","chorus"):
        if not (Path(__file__).resolve().parent/"metrics"/(name+"_runs_001.csv")).is_file():continue
        for rec in rows("runs",name):
            t=time.monotonic()
            seed=rec["seed"]
            data=[v for v in rows("items",name)if v["seed"]==seed]
            assert pin(data)==rec["items"]and rec["exam"]==rec["repeat"]
            valid=[v for v in rows("gates",name)if v["seed"]==seed]
            for (a,),m in buckets(data,"arm").items():
                for side,deck,stage in (("confirm",earlier,"original"),("new",added,"additional")):
                    if side=="new"and name!="chorus":continue
                    panels=[r for r in m if r["panel"]==side]
                    cases=decode(panels,deck)
                    tags=dict(study=name,seed=seed,arm=a,panel=side)
                    group=list(summarise(cases,tags))
                    first=group[0]
                    old,=[v for v in valid if v["arm"]==a and v.get("stage",stage)==stage]
                    assert (first["complete"],first["quiet"],1920-first["miss"])==(
                            old["confirm"],old["confirm_unsafe"],old["period"]+old["comma"])
                    summary.extend(group)
                    index.append(dict(**tags,inputs=pin(panels),cases=pin(cases),report=pin(group)))
            assert time.monotonic()-t<600
    assert index
    return dict(index=index,summary=summary)


def test():
    def make(fn):
        return measure({k:[int(fn(*k)<0),abs(fn(*k)),fn(*k)]for k in KEYS})
    a=make(right)
    assert a["both"]==a["exact"]==a["eligible"]==1 and a["aligned"]==4*a["power"]
    assert a["command"]==a["coupled"]==a["power"]//2
    b=make(lambda s,x,y:-right(s,x,y))
    assert b["backwards"]==b["reverse"]==1 and b["select"]<0
    for j in (0,1):
        z=make(lambda s,x,y:(x,y)[j])
        assert z[("first","last")[j]]==z["tie"]==1
        assert z["agreement"] and z["coupled"]==0 and not z["eligible"]
    c=make(lambda s,x,y:3+right(s,x,y))
    assert c["eligible"]and c["both"]and c["quiet"]==4
    d=make(lambda s,x,y:3*x+right(s,x,y))
    assert d["both"]and not d["eligible"]
    for values in product((1,-1),repeat=8):
        m=measure({k:[int(r<0),1,r]for k,r in zip(KEYS,values)})
        assert m["exact"]==m["eligible"]
    print("VOICEPRINT checked exact contrasts and 256 decision patterns")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==2
    assert sys.argv[1]in ("test","collect","verify")
    test()
    if sys.argv[1]!="test":
        for key,values in calculate().items():
            if sys.argv[1]=="collect":
                for j in range(0,len(values),512):output(f"voiceprint_{key}_{1+j//512:03d}.csv",values[j:j+512])
            assert list(rows(key,"voiceprint"))==values
            print("VOICEPRINT",key,len(values),pin(values)[:16])
