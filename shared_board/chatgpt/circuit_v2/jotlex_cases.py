"""JOTLEX. Counterbalanced questions about the same isolated printed entry.
Only the contact sequence is model input. Competitors follow free completion.
"""
from collections import Counter,defaultdict
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from jot_cases import ROWS,ASK
from jot_lessons import THING,LOOK,END,NOTES,STEPS,BATCH,TICKS,ANSWER,CODE

NAMES="zuv roqx vebni tebsu deqol nakuzo nivqar ovnali simzaro givkora qoz lufzi tuqpak arpelu wuvmepo defqira".split()
FRAMES=(*ASK,LOOK[0]+END[0])
FIELDS=("colour","object")
LIMIT=12
ORDER=("withheld","familiar","invented")
assert 16==len(set(NAMES)) and all(3<=len(n)<=7 and n.islower() for n in NAMES)


def deck():
    units=[]
    used=defaultdict(set)
    reserved={n for row in ROWS for pair in row for n in THING if n.startswith(pair.split()[1]) and n!=pair.split()[1]}
    for i,four in enumerate(ROWS):
        for j,page in enumerate(four):
            colour,noun=page.split()
            assert (noun in THING)==bool(i%2)
            for kind,name in (((ORDER[i%2],noun),) if i%2 else ((ORDER[0],noun),(ORDER[2],NAMES[4*(i//2)+j]))):
                left=colour+" "+name
                options=[n for n in THING if n!=name and n!=colour and (colour+" "+n) in NOTES and n not in used[kind]
                         and (n not in reserved or n.startswith(name))]
                right=min(options,key=lambda n:(not n.startswith(name),abs(len(n)-len(name)),n))
                used[kind].add(right)
                units.append((kind,4*i+j,left,colour+" "+right))
    assert len(units)==48 and len(set(u[2] for u in units))==48
    return units


def exams():
    for group,slot,left,right in deck():
        for j,frame in enumerate(FRAMES):
            for k,field in enumerate(FIELDS):
                for side,(page,other) in enumerate(((left,right),(right,left))):
                    for hidden in (0,1):
                        colour,noun=page.split()
                        wanted="unknown" if hidden else (colour,noun)[k]
                        other_word=other.split()[1] if k else noun
                        foil=(colour,noun)[k] if hidden else other_word
                        assert wanted!=foil and noun!=colour and len(page)<74
                        yield dict(group=group,slot=slot,frame=j,field=field,side=side,hidden=hidden,
                                   page="" if hidden else page,q=frame.format(field),answer=wanted,foil=foil,
                                   other=(colour,noun)[1-k],noun=noun,colour=colour)


def signature(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def trace(data,encode):
    # Only answer-marked complete turns contained inside a 129-position example.
    assert data.shape==(STEPS,BATCH,TICKS+1)
    words=sorted({v for t in exams() for v in [t["colour"],t["noun"]]})
    keys={tuple(encode(w)):w for w in words}
    assert len(keys)==len(words)
    note=Counter()
    allcols=Counter()
    x=data.reshape(-1,TICKS+1)
    # 2 introduces an assistant response. 5 returns from a viewed page.
    v=x&CODE
    is_answer=(x&ANSWER)>0
    batch,j=np.nonzero(((v[:,:-1]==2)|(v[:,:-1]==5))&is_answer[:,1:])
    for b,p in zip(batch,j,strict=True):
        e=p+1
        while e<min(p+LIMIT+2,TICKS+1) and is_answer[b,e] and v[b,e]>=8:
            e+=1
        if e>=TICKS+1 or v[b,e]!=3 or not is_answer[b,e]:
            continue
        w=keys.get(tuple(v[b,p+1:e]))
        if w:
            allcols[w]+=1
            if b%BATCH<8 and v[b,p]==5:
                note[w]+=1
    assert all(not allcols[n] for n in NAMES)
    assert all(note[r.split()[1]] for _,_,l,r in deck())
    return {w:dict(notebook=note[w],total=allcols[w]) for w in words}


def clean(r):
    return {k:r[k] for k in ("group","slot","frame","field","side","hidden")}


def result(r,info,enc,data):
    route=data["open"]==4 and data["back"]==5
    assert (data["back"]!=-1)==(data["open"]==4)
    assert (data["stop"]!="none")==route
    valid=route and data["stop"]=="sent"
    right=valid and data["reply"]==r["answer"]
    obj=r["field"]=="object"
    loga,logb=data["loga"],data["logb"]
    assert all(a<=0 and np.isfinite(a) for a in (loga,logb))
    if not route:
        assert loga==logb==0
    a,b=r["answer"],r["foil"]
    view=(" " if obj else "")+a
    prefix=int(obj and not r["hidden"] and b.startswith(a))
    return dict(**clean(r),opens=int(data["open"]==4),route=int(route),sent=int(valid),
                exact=int(right),extended=int(valid and not right and data["reply"].startswith(a)),
                other_field=int(valid and data["reply"]==r["other"]),
                competitor=int(valid and data["reply"]==b),
                golden=int(route and loga>logb),margin=round(loga-logb,6),
                prefix=prefix,reads=info[r["noun"]]["notebook"],all_answers=info[r["noun"]]["total"],
                printed=0 if r["hidden"] else len(enc(view)),spoken=len(enc(a)),
                overlap=int(not r["hidden"] and enc(view)==enc(a)),length=len(a),
                foil_length=len(b),foil_pieces=len(enc(b)))


def collapse(rows):
    assert len(rows)==1920
    scores=("opens","route","sent","exact","extended","other_field","competitor","golden","margin")
    bins=defaultdict(list)
    for r in rows:
        key=tuple(r[k] for k in ("group","field","frame","side","hidden"))
        bins[key].append(r)
    cells=[]
    main=dict(n=len(rows),route=sum(r["route"] for r in rows))
    for group in ORDER:
        for fld in FIELDS:
            gaps=[]
            scores_by=[]
            for f in range(len(FRAMES)):
                for hidden in (0,1):
                    sides=[bins[group,fld,f,side,hidden] for side in (0,1)]
                    assert all(len(side)==16 for side in sides)
                    assert [r["slot"] for r in sides[0]]==[r["slot"] for r in sides[1]]
                    gap=sum(y["exact"]-x["exact"] for x,y in zip(*sides,strict=True))
                    if not hidden:
                        gaps.append(gap)
                        scores_by.append(sum(r["exact"] for r in sides[0]))
                    for s,side in enumerate(sides):
                        tab=dict(group=group,field=fld,frame=f,side=s,hidden=hidden,n=len(side),
                                 **{key:round(sum(v[key] for v in side),6) for key in scores})
                        tab.update(prefix=sum(v["prefix"] for v in side),
                                   lost=sum(bool(x["exact"] and not y["exact"]) for x,y in zip(*sides,strict=True)),
                                   improved=sum(bool(y["exact"] and not x["exact"]) for x,y in zip(*sides,strict=True)))
                        cells.append(tab)
            code=group+"_"+fld
            main[code]=sum(scores_by)
            main[code+"_practice"]=sum(scores_by)+sum(gaps)
            main[code+"_min_gap"]=min(gaps)
            main[code+"_range"]=max(scores_by)-min(scores_by)
    for hidden in [0,1]:
        for fld in FIELDS:
            part=[r for r in rows if r["hidden"]==hidden and r["field"]==fld]
            main[("blank_" if hidden else "shown_")+fld]=sum(r["exact"] for r in part)
    main["access"]=main["route"]*100>=95*main["n"]
    main["colour"]=main["shown_colour"]*100>=480*90
    main["within_gap"]=main["withheld_object_min_gap"]*100>=20*16
    main["name_gap"]=main["invented_object_min_gap"]*100>=20*16
    return main,cells
