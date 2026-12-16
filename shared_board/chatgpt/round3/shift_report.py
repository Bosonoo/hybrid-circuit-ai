"""R3SHIFT. Rebuild every live change and the shortest legal path after it."""
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from shift_exam import (N,SALTS,STYLES,LIMIT,scene,switches,selected,ALPHA,ARRIVE,
                        WAIT,LAWS,TAGS,OUT,CODE)
from shift_world import WALK,VECTORS,BEAT
from flood_report import read,write


def replay(deck,rec,i):
    actions=rec["actions"]
    assert 1<=len(actions)<=LIMIT
    x,y=deck.old.start[i].tolist()
    h=len(deck.old.cell[i])
    moves=0
    optimal=True
    hit=False
    stopped=False
    change=-1
    after=-1
    delay=-1
    next_first=False
    for t,letter in enumerate(actions):
        assert not hit and not stopped
        act=ALPHA.index(letter)
        different=switches(deck.kind,t,moves)
        if different and change<0:
            change=t
        now=deck.new if different else deck.old
        cell=now.cell[i]
        depth=now.depth[i]
        distance=int(depth[y,x])
        assert cell[y,x]!=1
        if act==WAIT:
            continue
        if t in rec["held"]:
            raise AssertionError("movement on paused sensor")
        if (different or deck.kind=="still") and after<0:
            after=t
            delay=t-max(0,change)
        if act==ARRIVE:
            stopped=True
            correct=distance==0
        else:
            a,b=VECTORS[act]
            x+=a
            y+=b
            moves+=1
            hit=not(0<=x<h and 0<=y<h) or bool(cell[y,x]==1)
            correct=not hit and distance>0 and depth[y,x]==distance-1
        if t==after:
            next_first=bool(correct)
        optimal=optimal and bool(correct)
    assert rec["change"]==change and (hit or stopped or len(actions)==LIMIT)
    for key in ("pulse","held"):
        a=rec[key]
        assert sorted(set(a))==a and all(0<=t<len(actions) for t in a)
    required=deck.kind!="still"
    valid=(change>=0)==required
    proper=valid and stopped and deck.new.cell[i,y,x]==2
    if deck.kind=="sealed":
        proper=valid and len(actions)==LIMIT and after<0 and moves==WALK
        next_first=proper
    elif deck.kind!="still":
        proper=proper and 0<=delay<=96
    pulse=rec["pulse"]
    detector=(not pulse) if not required else valid and len(pulse)==1 and 0<=pulse[0]-change<=3
    return dict(arrival=bool(proper),exact=bool(proper and optimal),crash=hit,detector=detector,
                first=bool(next_first),reached=valid,delay=delay,moves=moves,time=len(actions),
                events=len(pulse),pauses=len(rec["held"]))


def grade(deck,data):
    assert len(data)==N
    results=[replay(deck,v,j) for j,v in enumerate(data)]
    rates={}
    raw={}
    for key in results[0]:
        scores=np.array([x[key] for x in results],dtype=float)
        raw[key]=scores
        if key in ("delay","moves","time","events","pauses"):
            continue
        rates[key]=scores.reshape(2,-1).mean(0)
        if key in ("first","exact","arrival"):
            rates["pair_"+key]=scores.reshape(2,-1).min(0)
    return rates,raw


def primary(style):
    bars=dict(pair_exact=75,arrival=85,first=90,detector=95)
    top=dict(crash=5)
    if style=="sealed":
        bars.update(arrival=95,pair_exact=90)
    if style in ("turn","flash"):
        bars.update(gain_stuck=50)
    if style=="flash":
        bars.update(gain_literal=50,gain_isolated=50)
    return bars,top


def report(tags=TAGS,code=CODE):
    torch.set_num_threads(1)
    root=OUT/code
    table=[]
    interval=[]
    decks={(s,k):scene(s,k) for s in SALTS for k in STYLES}
    for tag in tags:
        meta=read(root/(tag+"_test.json"))
        fit=read(OUT/"R3FLOOD"/(tag+"_fit.json"))
        assert meta["tag"]==tag and meta["model"]==fit["model"] and meta["ended"]>=meta["started"]
        assert len(meta["trials"])==len(decks)
        for (s,k),w in decks.items():
            panel=meta["trials"][f"{s}_{k}"]
            assert panel["proof"]==w.proof()
            record=panel["film"]
            assert set(record)=={a for a in LAWS if selected(a,k)}
            scores={name:grade(w,d) for name,d in record.items()}
            base=np.full(N//2,2/N)
            draws=np.random.default_rng(s+78173).multinomial(N//2,base,2000)
            for law,(vals,raw) in scores.items():
                marker=dict(model=tag[:2],seed=int(tag[-1]),salt=s,style=k,law=law)
                row=dict(marker)
                for alt in LAWS[1:]:
                    key="gain_"+alt
                    if law=="live" and alt in scores:
                        vals[key]=vals["pair_exact"]-scores[alt][0]["pair_exact"]
                    row[key]=""
                for key,v in vals.items():
                    row[key]=float(100*v.mean())
                    lo,hi=np.percentile(100*(draws @ v)/(N//2),(2.5,97.5))
                    interval.append(dict(**marker,measure=key,rate=row[key],low=lo,high=hi))
                for key in ("delay","moves","time","events","pauses"):
                    a=raw[key]
                    keep=a[a>=0]
                    row[key]=float(keep.mean()) if len(keep) else ""
                bars,top=primary(k) if law=="live" else ({},{})
                failed=[a for a,b in bars.items() if row[a]<b]+[a for a,b in top.items() if row[a]>b]
                row.update(primary=int(law=="live"),passed=int(not failed),failed="|".join(failed))
                table.append(row)
                if law=="live":
                    print(tag,s,k,round(row["pair_exact"],2),round(row["arrival"],2),row["failed"])
    if tags==TAGS:
        write(root/"per_panel.csv",table)
        write(root/"intervals.csv",interval)


def teacher(deck,i):
    x,y=deck.old.start[i].tolist()
    actions=""
    count=0
    change=-1
    for t in range(LIMIT):
        changed=switches(deck.kind,t,count)
        if changed and change<0:
            change=t
        d=(deck.new if changed else deck.old).depth[i]
        if (deck.kind=="early" and t<BEAT) or d[y,x]<0:
            actions+=ALPHA[WAIT]
        elif d[y,x]==0:
            actions+=ALPHA[ARRIVE]
            break
        else:
            pick=next(j for j,(a,b) in enumerate(VECTORS) if d[y+b,x+a]==d[y,x]-1)
            a,b=VECTORS[pick]
            x+=a
            y+=b
            count+=1
            actions+=ALPHA[pick]
    return dict(actions=actions,change=change,pulse=[] if change<0 else [change],held=[])


def check():
    torch.set_num_threads(1)
    for s in SALTS:
        for k in STYLES:
            deck=scene(s,k)
            data=[teacher(deck,i) for i in range(N)]
            scores,_=grade(deck,data)
            assert all(scores["pair_exact"]) and all(scores["detector"])
            if k=="still":
                data[0]["actions"]=ALPHA[WAIT]*LIMIT
                scores,_=grade(deck,data)
                assert sum(scores["pair_exact"])==N//2-1
    print("Teacher paths, changes, closed gates and inserted timeout verified.")


if __name__=="__main__":
    if "--check" in sys.argv:
        check()
    else:
        report()
