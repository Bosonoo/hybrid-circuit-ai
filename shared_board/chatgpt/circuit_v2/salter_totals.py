"""SALTER. Recount all scores from four-bit masks for the four requests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wickerr_cases import COURSE,ARMS,TESTS


def scored(matches):
    assert len(matches)==24 and set(matches)==set(range(24))
    bits={}
    for j,text in matches.items():
        assert text.startswith("m")and len(text)==13
        for d in range(4):
            item=[int(k,16)for k in text[1+3*d:4+3*d]]
            bits[j,d]=tuple(int(v==15)for v in item)
    return bits


def worlds(t):
    return {k for k,z in t.items()if all(z)}


def measure(t,where):
    keys=[k for k in t if where==-1 or k[0]%2==where]
    def positive(index):return sum(t[k][index]for k in keys)
    pairs=sum(t[k][0]and t[k[0],k[1]^2][0]for k in keys if k[1]<2)
    return dict(n=len(keys),job=positive(0),item=positive(1),effect=positive(2),
                worlds=sum(all(t[k])for k in keys),pairs=pairs,
                groups=sum(all(all(t[k[0],j])for j in range(4))for k in keys if k[1]==0))


def summary(dest,key,receipts):
    stored={}
    for z in receipts:
        k=z["panel"],z["mode"]
        group=stored.setdefault(k,{})
        assert z["j"]not in group
        group[z["j"]]=z["hit"]
    modes=("full","early")if key["arm"]=="gru"else ("full","early","matrix","query")
    assert len(stored)==16+len(TESTS)*len(modes)
    alltests={p:{m:scored(stored[p,m])for m in modes}for p in TESTS}
    cells=[scored(stored["mask"+str(n),"full"])for n in range(16)]
    assert cells[0]==alltests["common"]["full"] and cells[15]==alltests["far"]["full"]
    for p,v in alltests.items():
        normal=worlds(v["full"])
        for mode,condition in v.items():
            current=worlds(condition)
            for part in (-1,0,1):
                here=lambda rows:sum(part<0 or j%2==part for j,d in rows)
                counts=measure(condition,part)
                dest["panels"].append(dict(**key,panel=p,mode=mode,part=part,**counts,
                   fixed=here(current-normal),broke=here(normal-current),base=here(normal)))
    cuts=[]
    for n,z in enumerate(cells):
        for part in (-1,0,1):
            dest["factorial"].append(dict(**key,mask=n,part=part,**measure(z,part)))
    for k,name in enumerate(("opening","owners","status","question")):
        good=bad=0
        for n,v in enumerate(cells):
            if n&(1<<k):continue
            a=worlds(v)
            b=worlds(cells[n^(1<<k)])
            good+=len(b-a)
            bad+=len(a-b)
        cuts.append(bad-good)
        dest["effects"].append(dict(**key,factor=name,n=768,loss=bad-good,spoils=bad,repairs=good))
    values=alltests["far"]
    baseline=worlds(values["full"])
    earlier=worlds(values["early"])
    gain=len(earlier)-len(baseline)
    common=alltests["common"]
    loss=len(worlds(common["full"]))-len(worlds(common["early"]))
    helpful=gain>=12 and len(earlier-baseline)>=2*len(baseline-earlier)and loss<=3
    top,other=sorted(cuts,reverse=True)[:2]
    leader=("opening","owners","status","question")[cuts.index(top)]
    query=None if "query"not in modes else len(worlds(values["query"]))-len(worlds(values["matrix"]))
    dest["decision"].append(dict(**key,n=96,initial=len(baseline),earlier=len(earlier),
        delta=gain,repairs=len(earlier-baseline),spoils=len(baseline-earlier),
        familiar_loss=loss,disturbed=int(helpful),inquiry_gain="na"if query is None else query,
        prefer=int(query is not None and query>=10),leader=leader,loss=top,other=other,
        clear=int(5*top>768 and 10*(top-other)>=768),primary=int(key["course"]=="varied"and key["arm"]=="window")))
