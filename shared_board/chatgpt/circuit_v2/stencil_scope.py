"""STENCIL. Cross the active wording and scope on the same role assignments after free decisions."""
from pathlib import Path
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stencil_counts import (block, ARMS, FAMILIES, KEYS, DESIGN, rows, unpack, pin, verify_scores)
from quadrant_counts import one, SIDE
from report import output


def measures(box):
    z=one(box)
    actual=[r[0]for r in box]
    p=[r[2]for r in box]
    assert [q[0]for q in SIDE]==[0,0,1,1]
    return dict(correct=int(z["pattern"]=="live"),nonroute=int(p[0]>0 and p[1]>0 and p[2]<0 and p[3]<0),
        active=int(min(p[:2])>max(p[2:])),reverse=int(max(p[:2])<min(p[2:])),
        other=int(min(p[::2])>max(p[1::2])),negative=int(max(p[::2])<min(p[1::2])),
        sensitivity=int(z["good"]),route=sum(k>=2 for k in actual),miss=z["miss"],unsafe=z["harm"])


def contrast(i,a,records,families=FAMILIES,keys=KEYS,lines=lambda j:block("stencil",j)):
    assert len(records)==24
    obs={}
    texts={}
    for j,row in enumerate(records):
        intro,punct,v=keys[j]
        samples=lines(j)
        assert row["index"]==j and pin(samples)==row["text"]
        y=unpack(row)
        verify_scores(row,y)
        for t,(opening,group,which)in enumerate(DESIGN):
            for n in range(4):
                now=n%2
                rival=now^int(v=="conflict")
                key=(group,intro,punct,opening,which,n//2,now,rival)
                assert key not in obs
                obs[key]=y[n][t]
                texts[key]=samples[t][n]
    assert len(obs)==2304
    # Form 0 and form 1 must receive the identical two quotes at identical
    # positions once role, command, source and order are all exchanged.
    for key,line in texts.items():
        group,intro,punct,opening,which,order,now,rival=key
        other=(group,intro,punct,opening,1-which,1-order,rival,now)
        twin=texts[other]
        assert line!=twin and line.split('"')[1::2]==twin.split('"')[1::2]
    sums=[]
    matched=[]
    for m,name in enumerate(families):
        base=sorted(set(k[1:4]+k[5:6] for k in obs if k[0]==m))
        assert len(base)==96
        keep={}
        for c in (0,1):
            for intro,punct,opening,order in base:
                g=(m,intro,punct,opening,c,order)
                keep[intro,punct,opening,c,order]=measures([obs[g+z]for z in SIDE])
            group=[val for k,val in keep.items() if k[3]==c]
            assert len(group)==96
            tag=dict(seed=i,arm=a,family=name)
            sums.append(dict(**tag,wording=c,quartets=len(group),
                          **{f:sum(e[f]for e in group)for f in group[0]}))
        pairs=[(keep[s,u,j,0,q],keep[s,u,j,1,1-q])for s,u,j,q in base]
        matched.append(dict(**tag,pairs=len(pairs),switched=sum(p["active"]*q["active"]for p,q in pairs),
                  rigid_zero=sum(p["active"]*q["other"]for p,q in pairs),
                  rigid_one=sum(p["other"]*q["active"]for p,q in pairs),
                  delivered=sum(p["correct"]*q["correct"]for p,q in pairs),
                  ordered=sum(p["nonroute"]*q["nonroute"]for p,q in pairs)))
    return sums,matched


def derive():
    data=[r for r in rows("items","stencil")if r["panel"]=="stencil"]
    totals=[]
    mirrored=[]
    for i in sorted({q["seed"]for q in data}):
        for a in ARMS:
            scores,pairs=contrast(i,a,[r for r in data if r["seed"]==i and r["arm"]==a])
            totals.extend(scores)
            mirrored.extend(pairs)
    return dict(role=totals,mirrors=mirrored)


if __name__=="__main__":
    assert len(sys.argv) in (1,2)and sys.argv[1:] in ([],["emit"])
    for label,table in derive().items():
        if len(sys.argv)==2:output("stencil_"+label+"_001.csv",table)
        assert table and list(rows(label,"stencil"))==table
        if label=="mirrors":
            for r in table:print("STENCIL scope",*r.values())
