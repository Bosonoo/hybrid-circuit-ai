"""FRESNEL. Rebuild every opposed decision and whole case from the public choices."""
from pathlib import Path
from itertools import product
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fresnel_cases import FRAMES,FRESH,FAMILIES,KEYS,VIEWS,KINDS,manifest,design,pin
from livery_counts import rows,buckets,masks
ARMS=("sweepcov","middle","middleproduct","middlecov","middleboth","middlelive","middlereverse")
EVAL=tuple(design())
FIELDS=("attempts","agree_correct","conflict_correct","quiet_failed","go_missed","other",
        "role_pairs","role_ranked","role_backwards","role_tied","rival_both","rival_changed",
        "comma_gain","comma_loss","opened","initial","last","stops","complete")
RAW=("runs","models","items")


def unpack(row):
    y=[[[row[f"p{n}_{r}_{k}"]for k in range(3)]for r in range(24)]for n in range(4)]
    assert all(t[1]>=0 for u in y for t in u)
    assert pin(y)==row["readout"]and all(row[k]==v for k,v in masks(y).items())
    return y


def scene(allrows):
    # Keys (suffix punctuation, quotation relation, active wording, order+decision).
    assert len(allrows)==32
    at=lambda c,k,t,n:allrows[c,k,t,n][0]
    lead=lambda c,t,n:allrows[c,"conflict",t,n][2]
    outcomes={key:int(row[0]==key[3]%2) for key,row in allrows.items()}
    good=lambda c,k,t,n:outcomes[c,k,t,n]
    freq=lambda test:sum(v for (c,k,t,n),v in outcomes.items()if test(c,k,t,n))
    voice=[]
    for c,n in product(VIEWS,range(4)):
        a=lead(c,0,n)
        b=lead(c,1,3-n)
        voice.append(((b-a)if n%2 else (a-b),
                      good(c,"conflict",0,n)*good(c,"conflict",1,3-n)))
    rival=[(good(c,"agree",t,n)*good(c,"conflict",t,n),
            at(c,"agree",t,n)!=at(c,"conflict",t,n))
            for c,t,n in product(VIEWS,range(2),range(4))]
    change=[good("comma",k,t,n)-good("period",k,t,n)
            for k,t,n in product(KINDS,range(2),range(4))]
    right=sum(outcomes.values())
    again=all(v for v in outcomes.values())
    go=freq(lambda c,k,t,n:n%2==0)
    stop=right-go
    return dict(attempts=32,agree_correct=freq(lambda c,k,t,n:k=="agree"),
                conflict_correct=freq(lambda c,k,t,n:k=="conflict"),
                quiet_failed=16-stop,go_missed=16-go,other=sum(t[0]>=2 for t in allrows.values()),
                role_pairs=sum(b for _,b in voice),role_ranked=sum(a>0 for a,_ in voice),
                role_backwards=sum(a<0 for a,_ in voice),role_tied=sum(a==0 for a,_ in voice),
                rival_both=sum(a for a,_ in rival),rival_changed=sum(b for _,b in rival),
                comma_gain=change.count(1),comma_loss=change.count(-1),opened=go,
                initial=freq(lambda c,k,t,n:n>=2),last=freq(lambda c,k,t,n:n<2),
                stops=stop,complete=int(again))


def assess(i,items):
    by=buckets(items,"arm")
    assert set(by)=={(a,)for a in ARMS}
    out=[];groups=[];deltas=[];gates=[];details=[]
    raw={};whole={};surfaces={};support={}
    for a in ARMS:
        source=by[a,]
        assert len(source)==48 and [v["messages"]for v in source]==manifest()
        blocks=defaultdict(dict)
        for key,row in zip(KEYS,source,strict=True):
            frame,c,k=key
            assert (row["frame"],row["view"],row["kind"])==key
            y=unpack(row)
            for m,name in enumerate(FAMILIES):
                points=[]
                for r,(op,bank,t)in enumerate(EVAL):
                    if bank!=m:continue
                    for n in range(4):
                        blocks[frame,op,name][c,k,t,n]=y[n][r]
                        points.append((t,n,y[n][r][0]))
                tag=dict(seed=i,arm=a,frame=frame,view=c,kind=k,family=name)
                assert len(points)==32
                for t in range(2):
                    for first in range(2):
                        q=[(n,j)for u,n,j in points if u==t and n//2==first]
                        assert len(q)==8
                        details.append(dict(**tag,active=t,first=first,n=8,
                            accepted=sum(j==0 for n,j in q if n%2==0),
                            silent=sum(j==1 for n,j in q if n%2),
                            route=sum(j>=2 for n,j in q)))
        assert len(blocks)==144
        for (frame,j,name),lines in blocks.items():
            r=scene(lines)
            assert list(r)==list(FIELDS)
            assert r["role_ranked"]+r["role_backwards"]+r["role_tied"]==8
            assert r["initial"]+r["last"]==r["agree_correct"]+r["conflict_correct"]
            out.append(dict(seed=i,arm=a,frame=frame,opening=j,family=name,fresh=int(frame in FRESH),**r))
        raw[a]=blocks
        whole[a]={k for k,v in blocks.items()if k[0]in FRESH and all(w[0]==s[3]%2 for s,w in v.items())}
        section=[r for r in out if r["arm"]==a]
        for axis,tag in [("scope",w)for w in ("reference","fresh")]+[("frame",f)for f in FRAMES]+[("family",b)for b in FAMILIES]:
            if axis=="scope":g=[r for r in section if r["fresh"]==int(tag=="fresh")]
            elif axis=="family":g=[r for r in section if r["family"]==tag and r["fresh"]]
            else:g=[r for r in section if r["frame"]==tag]
            assert len(g) in (12,24,40,120)
            groups.append(dict(seed=i,arm=a,axis=axis,level=tag,n=len(g),**{k:sum(s[k]for s in g)for k in FIELDS}))
        byview=[]
        for c in VIEWS:
            g=[r for r in details if r["arm"]==a and r["view"]==c and r["frame"]in FRESH]
            active=sum(r["accepted"]for r in g)
            assert len(g)*4==960
            byview.append(active)
        surfaces[a]=byview
    for a,controls in (("middlecov",("middle","middleproduct")),
                       ("middlelive",("middlecov","middleboth","middlereverse"))):
        conditions=[]
        for b in controls:
            x,y=whole[b],whole[a]
            fixed=y-x
            broken=x-y
            delta=len(fixed)-len(broken)
            key=lambda k:k[2]=="new"
            novel=sum(map(key,fixed))-sum(map(key,broken))
            introduced=removed=0
            for name,g in raw[a].items():
                for marker,choices in g.items():
                    if marker[3]%2==0:continue
                    now=choices[0]!=1
                    was=raw[b][name][marker][0]!=1
                    introduced+=int(now and not was)
                    removed+=int(was and not now)
            conditions.append(int(delta>=12 and novel>=4 and not introduced))
            deltas.append(dict(seed=i,arm=a,other=b,fresh=120,before=len(x),after=len(y),repairs=len(fixed),
                         spoils=len(broken),gain=delta,novel=novel,new_quiet=introduced,fixed_quiet=removed,
                         better=conditions[-1]))
        support[a]=int(all(conditions))
    for a in ARMS:
        block=[v for v in groups if v["arm"]==a]
        q={(r["axis"],r["level"]):r["complete"]for r in block}
        fresh=q["scope","fresh"]
        assert fresh==len(whole[a])
        old=q["scope","reference"]
        rare=q["family","new"]
        low=min(q["frame",w]for w in FRESH)
        wrong=sum(r["quiet_failed"]for r in block if r["axis"]=="scope")
        good=int(fresh>=108 and rare>=36 and low>=9 and old==24 and not wrong and min(surfaces[a])>=912)
        gates.append(dict(seed=i,arm=a,fresh=fresh,new=rare,minimum=low,references=old,
                          quiet_failed=wrong,period=surfaces[a][0],comma=surfaces[a][1],
                          evidence=support.get(a,-1),absolute=good))
    return dict(decisions=details,cases=out,summary=groups,paired=deltas,gates=gates)


def total(table):
    results=defaultdict(list)
    runs=table["runs"]
    seeds=[r["seed"]for r in runs]
    assert seeds and len(set(seeds))==len(seeds)
    assert all({r["seed"]for r in g}==set(seeds)for g in table.values())
    for r in runs:
        i=r["seed"]
        v={k:[z for z in table[k]if z["seed"]==i]for k in RAW[1:]}
        assert all(r[k]==pin(z)for k,z in v.items())
        assert r["deck"]==pin(manifest())and r["queries"]==4608
        assert [z["arm"]for z in v["models"]]==list(ARMS)
        assert len({z["words"]for z in v["models"]})==1
        for k,ensemble in buckets(v["items"],"frame","kind","view").items():
            assert len({z["signals"]for z in ensemble})==1
        for k,z in assess(i,v["items"]).items():results[k].extend(z)
    return results


def verify():
    tables={k:list(rows(k,"fresnel"))for k in RAW}
    for k,data in total(tables).items():assert data==list(rows(k,"fresnel")),k
    for g in rows("gates","fresnel"):print("FRESNEL",*g.values())


if __name__=="__main__":verify()
