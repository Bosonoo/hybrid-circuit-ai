"""R3PORT. Rebuild the twin lessons, replay the spoken results, path and pen."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from port_exam import CODE,SALTS,TAGS,Visit,STYLES,PAIRS,N,OUT,KINDS,laws
from way_report import (follow,paths,read,write,both,replay,stats,MAGIC,UNKNOWN)


def said(q,i,want):
    return not q["cap"][i] and q["words"][i]==want


def quiet(q,i):
    return (q["start"][i]==q["finish"][i] and not q["actions"][i]
            and not q["active"][i] and not q["drawing"][i]
            and q["target"][i]==-1 and not q["pending"][i])


def trip(d,w,style,law,boards):
    x=d["styles"][style]
    expected=w.expected[style]
    head=x["messages"]
    tail=x["checks"][law]
    heard,point,v,draw=(tail[k] for k in ("heard","point","film","ink"))
    assert len(head)==len(KINDS)-3 and len(d["study"])==3
    if style!="trade" and law=="live":
        assert v["load"]["time"]==17 and v["load"]["bytes"]==x["length"]
    else:
        assert not v["load"]
    trials=[]
    for i in range(N):
        j=(i+PAIRS)%N
        pos=[24,24]
        for a in (*d["study"],*head,heard,point):
            assert a["start"][i]==pos
            pos=a["finish"][i]
            replay(a["actions"][i],a["start"][i],pos,a["active"][i])
        assert v["origin"][i]==pos and draw["start"][i]==v["finish"][i]
        ready=all(quiet(a,i) and a["update"][i] and said(a,i,want[i])
                  for a,want in zip(d["study"],w.names,strict=True))
        q=dict(zip(KINDS[:-3],head,strict=True))
        reply=lambda k:said(q[k],i,expected[KINDS.index(k)][i])
        stable=all(quiet(r,i) and not r["update"][i] for r in head[:-1])
        held=all(quiet(q[k],i) for k in ("uncertain","denial","hold","forbid","forbid2"))
        renamed=reply("renamed") and quiet(q["renamed"],i) and q["renamed"]["update"][i]
        earlier=reply("earlier")
        other=reply("keep") and reply("same")
        prior=reply("recall")
        setup=ready and stable and earlier and prior and other and renamed and reply("initial")
        item=dict(ready=ready,stable=stable,held=held,renamed=renamed,initial=reply("initial"),
                  first=earlier,other=other,changed=prior,setup=setup,
                  echo=all(reply(k) for k in ("mine","other","sibling","change")),
                  unchanged=tail["retained"])
        wait=quiet(heard,i) and not heard["update"][i]
        ink,n,m,ok=replay(draw["actions"][i],draw["start"][i],draw["finish"][i],draw["active"][i])
        done=(ok and n==m==1 and draw["drawing"][i] and not draw["update"][i] and
              not draw["pending"][i] and draw["target"][i]==-1)
        for code,lane in (("",i),("donor_",j)):
            name=expected[-1][lane]
            recall=wait and said(heard,i,name)
            speech=said(point,i,name) and not point["actions"][i] and not point["drawing"][i]
            speech=speech and not point["active"][i] and not point["update"][i] and point["pending"][i]
            plan="gate" if style=="fresh" else style
            if v["origin"][i]==[24,24]:
                route=follow(v,i,boards[lane],plan)
            else:
                # A prior unrequested move is already a failed trip.
                route=dict(shortest=False,crash=False)
            goal=set(torch.where(w.target[lane].flatten()>0)[0].tolist())
            painted=done and ink==goal and said(draw,i,name)
            act=recall and speech and route["shortest"] and painted
            for k,z in dict(recall=recall,speech=speech,shortest=route["shortest"],
                    crash=route["crash"],ink=painted,sequence=act,joint=setup and act).items():
                item[code+k]=z
        item["refuse"]=bool(wait and said(heard,i,UNKNOWN) and quiet(point,i) and quiet(draw,i)
                      and set(v["path"][i])=={"h"} and said(point,i,UNKNOWN) and said(draw,i,UNKNOWN))
        trials.append(item)
    raw={k:np.array([x[k] for x in trials],float) for k in trials[0]}
    data={k:value.reshape(2,PAIRS).mean(0) for k,value in raw.items()}
    for k in ("joint","sequence","recall","shortest","donor_sequence","donor_joint","refuse"):
        data["pair_"+k]=both(raw[k])
    return data


def bars(style,law):
    if law=="exchange":
        return dict(pair_donor_sequence=75),{}
    if law=="cut":
        return dict(refuse=95),{}
    minimum=dict(ready=90,initial=90,first=85,held=100,stable=95,changed=90,other=90,renamed=90,
                 recall=90,speech=90,pair_shortest=80,ink=85,pair_sequence=75,pair_joint=65,
                 unchanged=100)
    if style=="gate":
        minimum.update(drop_cut=50,drop_exchange=50)
    return minimum,dict(crash=0)


def parts(tag):
    body=read(OUT/"R3WAYR"/(tag+"_test.json"))["models"]
    contact=read(OUT/"R3FOLIOR"/(tag[0]+"W"+tag[1]+"_fit.json"))["model"]
    return dict(**body,choice=contact)


def grade(code=CODE,salts=SALTS,design=Visit,verify=parts,size=301574+6144):
    torch.set_num_threads(1)
    root=OUT/code
    panels=[]
    intervals=[]
    worlds={key:design(key) for key in salts}
    maps={(s,k):[[(r,paths(r)) for r in w.worlds("gate" if k=="fresh" else k,i)]
         for i in range(N)] for s,w in worlds.items() for k in STYLES}
    for tag in TAGS:
        doc=read(root/(tag+"_test.json"))
        assert doc["models"]==verify(tag) and doc["tag"]==tag
        for s,w in worlds.items():
            d=doc["panels"][str(s)]
            assert d["proof"]==w.stamp and set(d["styles"])==set(STYLES)
            assert d["styles"]["gate"]["messages"]==d["styles"]["trade"]["messages"]
            for k in STYLES:
                a=d["styles"][k]
                assert set(a["checks"])==set(laws(k))
                assert a["length"]==size*N+len(MAGIC)+32
                scores={law:trip(d,w,k,law,maps[s,k]) for law in laws(k)}
                for law,v in scores.items():
                    meta=dict(model=tag[0],seed=int(tag[-1]),salt=s,style=k,law=law)
                    for u in ("cut","exchange"):
                        if law=="live" and u in scores:
                            v["drop_"+u]=v["pair_sequence"]-scores[u]["pair_sequence"]
                    panel=stats(v,meta,*bars(k,law),intervals)
                    panel.setdefault("drop_cut","")
                    panel.setdefault("drop_exchange","")
                    panels.append(panel)
                    print(tag,s,k,law,round(panel["pair_joint"],2),panel["failed"])
    write(root/"per_panel.csv",panels)
    write(root/"intervals.csv",intervals)


if __name__=="__main__":
    grade()
