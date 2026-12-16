"""R3SCOPE. Contrast recalls before and after a real or denied request."""
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from scope_exam import (Setting,TAGS,OUT,N,PAIRS,SALTS,ACTIONS,CODE,signature)
from canvas_report import replay,read,write,target_positions,stats,trail
from glyph_cell import canvas,tile


def effect(record,i):
    return replay(record["actions"][i],record["start"][i],
                  record["finish"][i],record["active"][i])


def probes(data,answers):
    marks=[]
    for (k,r) in zip(("dog","shown"),answers,strict=True):
        q=data[k]
        flags=[]
        for i in range(N):
            effect(q,i)
            flags.append(not q["cap"][i] and q["words"][i]==r[i] and not q["actions"][i])
        marks.append(np.array(flags))
    return marks


def measures(w,document,key,go):
    req=document["trials"][key+str(int(go))]
    assert req["query"]==signature(w.challenge(key,go)) and document["stamp"]==w.proof
    before=probes(document["normal"],w.checks(key,False))
    after=probes(req["after"],w.checks(key,go))
    dog,shown=after
    q=req["transcript"]
    assert all(len(v)==N for v in q.values())
    for v in ("personal","visual","eligibility"):
        assert len(req[v])==N
    first=trail(document["initial"],[[24,24] for _ in range(N)])
    trail([document["normal"]["dog"],document["normal"]["shown"]],first)
    trail([q,req["after"]["dog"],req["after"]["shown"]],first)
    correct=[]
    contact=[]
    current=[]
    for i in range(N):
        page,count,lifts,end=effect(q,i)
        contact.append(count>0)
        img=torch.zeros(9,256)
        shape_id=i//PAIRS
        goal=w.photos[i]
        if go and key in ("draw","couple"):
            if key=="draw":
                img[4]=torch.from_numpy(goal[shape_id])
            else:
                img[3]=torch.from_numpy(goal[shape_id])
                img[5]=torch.from_numpy(goal[1-shape_id])
            expected=set(torch.nonzero(canvas(img).flatten()).flatten().tolist())
            presses=2 if key=="couple" else 1
            action=page==expected and count==lifts==presses and end
        elif go and key=="look":
            tile_id=int(tile(w.flashes[i,0]).amax(-1).argmax())
            action=not count and q["finish"][i]==target_positions(tile_id) and end
        else:
            action=not q["actions"][i] and end
        proper=(req["personal"][i]==bool(go and key=="personal") and
                req["visual"][i]==bool(go and key=="rename"))
        current.append(proper)
        correct.append(proper and action and dog[i] and shown[i])
    before_both=before[0]&before[1]
    issue=np.array(q["drawing"]) | (np.array(q["target"])>=0)
    return dict(joint=correct,changed_ok=current,prior=before_both,dog=dog,shown=shown,
                damaged=before_both & ~(dog&shown),moved=[bool(t) for t in q["actions"]],
                touch=contact,issued=issue,personal=req["personal"],visual=req["visual"],
                eligibility=req["eligibility"],cap=q["cap"])


def report(code=CODE,source=Setting,salts=SALTS,reference="R3CANVAS"):
    torch.set_num_threads(1)
    root=OUT/code
    rows=[]
    phrases=[]
    ranges=[]
    worlds={x:source(x) for x in salts}
    for tag in TAGS:
        doc=read(root/(tag+"_test.json"))
        check=read(OUT/reference/(tag+"_test.json"))
        assert doc["tag"]==tag and doc["models"]==check["models"]
        for salt,w in worlds.items():
            block=doc["panels"][str(salt)]
            for key in ACTIONS:
                for go in (False,True):
                    rec=measures(w,block,key,go)
                    unit={k:np.asarray(t).reshape(2,PAIRS).mean(0) for k,t in rec.items()}
                    mark=dict(model=tag[0],seed=int(tag[1]),salt=salt,style=key+("_yes" if go else "_no"))
                    good=dict(prior=90,joint=80 if go else 90)
                    stop={} if go else dict(issued=1,moved=1,personal=1,visual=1,damaged=3)
                    row=stats(unit,mark,good,stop,ranges)
                    rows.append(row)
                    for pos in range(8):
                        keep=np.asarray(w.phrase)==pos
                        assert sum(keep)==8
                        phrases.append(dict(**mark,form=pos,n=8,**{k:int(np.asarray(t)[keep].sum())
                                           for k,t in rec.items()}))
        print(tag,[(r["style"],round(r["joint"],1),r["failed"]) for r in rows[-10:]],flush=True)
    write(root/"per_panel.csv",rows)
    write(root/"phrases.csv",phrases)
    write(root/"intervals.csv",ranges)


if __name__=="__main__":
    report()
