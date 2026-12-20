"""Independently reduce recorded hand currents. No policy call or answer repair."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from signpost_world import (stamp,COUNT,CAP,RADIUS,POWER,WIDTH,HEIGHT,make,frame,
              PANEL,fingerprint,FEEDBACK)
from signpost_run import TRIALS,arrange,QUIET,WAIT

N=COUNT*2
MINIMUM=dict(single=115,delay=109,twins=64,crowd=96,reverse=96)


def board(entry,wave,x0,art,loc,truth,key):
    path=wave[key+"_drive"]
    raw=wave[key+"_raw"]
    proposed=wave[key+"_q"].argmax(-1)
    assert path.shape==(CAP+1,N,3)==raw.shape and np.isfinite(raw).all() and np.isfinite(path).all()
    assert np.max(np.abs(path))<=1.00001
    assert entry["pixels"]==stamp(frame(x0,np.zeros(N,bool),art,loc,np.ones(N,bool)))
    # Independent integration. The policy never receives these coordinates.
    xy=x0.copy()
    idx=np.arange(N)
    pressed=np.zeros(N,bool)
    edges=np.zeros(N,int)
    landed=np.full(N,-1)
    release=np.zeros(N,int)
    pre=np.zeros(N,int)
    quiet=np.zeros(N,int)
    best=np.full((N,2),1.e9)
    start=np.zeros(N,int)
    for i in range(CAP+1):
        on=(edges==0)&(i<CAP)
        assert np.array_equal(path[i],raw[i]*on[:,None])
        pre+=(~on)&(raw[i,:,2]>=.65)
        quiet+=(~on)&(path[i]!=0).any(1)
        movement=(path[i,:,:2]*POWER).round().astype(np.int64)
        xy=(xy+movement).clip((0,0),(WIDTH-1,HEIGHT-1))
        held=((path[i,:,2]>=.65)&~pressed)|((path[i,:,2]>=.35)&pressed)
        new=held&~pressed
        release+=pressed&~held
        edges+=new
        start[new]=i+1
        d=np.sqrt(((loc-xy[:,None,:])**2).sum(2))
        best=np.minimum(best,d)
        near=np.argmin(d,axis=1)
        ok=new & (d.min(1)<=RADIUS)
        landed[ok]=near[ok]
        pressed=held
    assert np.array_equal(xy,wave[key+"_xy"]) and np.array_equal(landed,wave[key+"_actual"])
    assert stamp(landed)==entry["landed"] and stamp(proposed)==entry["proposals"]
    valid=(edges==1)&(release==1)&(~pressed)&(landed>=0)
    ans=dict(choose=proposed,hit=landed,target=truth,saw=np.ones(N,int),first=start,
          preferred=(proposed==truth),approached=best[idx,proposed]<=RADIUS,
          reached=best[idx,truth]<=RADIUS,press=edges,release=release,
          valid=valid,motor=valid&(landed==proposed),correct=valid&(landed==truth),
          stray=(edges>0)&(landed<0),held=pressed,quiet=quiet,prior=pre)
    return xy,ans


def score(kind,bundle,wave):
    scene=kind if kind in PANEL else "single"
    initial,cards,last,truth,order=world=make(scene)
    assert bundle["scene"]==fingerprint(world)
    stages={}
    x=initial
    valid=np.ones(N,bool)
    for j,(drawings,loc,y) in enumerate(cards):
        code="pick"+str(j)
        d=bundle["cards"][code]
        x,h=board(d,wave,x,drawings,loc,y,code)
        if not j:
            for k in ("drive","raw"):
                path=wave[code+"_"+k]
                assert np.array_equal(path[:,::2],path[:,1::2])
            assert np.array_equal(h["hit"][::2],h["hit"][1::2])
            assert h["preferred"].sum()==COUNT
        valid&=h["valid"]
        mark=FEEDBACK[(h["correct"]^(kind=="opposite")).astype(int)].copy()
        mark[h["hit"]<0]=0
        if kind=="missing":
            mark.fill(0)
        assert d["feedback"]["display"]==stamp(mark) and d["feedback"]["largest"]<=1.00001
        assert d["wait"]==(WAIT if kind=="delay" else QUIET)
        stages[code]=h
    read=[]
    for i in (0,1):
        key="again"+str(i)
        layout=order^i
        icons=arrange(cards[0][0],layout)
        _,h=board(bundle["cards"][key],wave,x,icons,last,truth^layout,key)
        h["donor"]=h["valid"]&(h["hit"]!=h["target"])
        read.append(h)
        stages[key]=h
    side=np.stack([z["choose"] for z in read])
    pair=lambda flag:flag.reshape(COUNT,2).all(1)
    expected=valid&read[0]["correct"]&read[1]["correct"]
    switched=valid&read[0]["donor"]&read[1]["donor"]
    proposed=read[0]["preferred"]&read[1]["preferred"]
    aimed=read[0]["motor"]&read[1]["motor"]
    both=pair(expected)
    donation=pair(switched)
    assert not (both&donation).any()
    stats=dict(groups=COUNT,starts=N,trials=len(stages)*N,initial=int(stages["pick0"]["correct"].sum()),
               acquired=int(valid.sum()),valid_pairs=int(pair(valid).sum()),
               chosen=int(proposed.sum()),choice_groups=int(pair(proposed).sum()),
               preserved=int((side[0]!=side[1]).sum()),executed=int(aimed.sum()),
               same=int(read[0]["correct"].sum()),reversed=int(read[1]["correct"].sum()),
               individuals=int(expected.sum()),complete=int(both.sum()),adoption=int(donation.sum()),
               held=int(sum(r["held"].sum() for r in stages.values())),
               off=int(sum(r["quiet"].sum() for r in stages.values())),
               extra=int(sum((r["press"]>1).sum() for r in stages.values())),
               out=int(sum(r["stray"].sum() for r in stages.values())),
               unmasked=int(sum(r["prior"].sum() for r in stages.values())),
               mark_drive=sum(u["feedback"]["pre"] for u in bundle["cards"].values() if "feedback" in u))
    pairs=dict(complete=both,adoption=donation,eligible=pair(valid),selected=pair(proposed),
              executed=pair(aimed),first=pair(stages["pick0"]["valid"]))
    return stats,stages,pairs


def result(s):
    wide={k:s[k]["complete"] for k in MINIMUM}
    full=all(wide[k]>=v for k,v in MINIMUM.items())
    unsafe=sum(s[k]["off"]+s[k]["held"] for k in s)
    equal=all(s[q]["complete"]==s["single"]["complete"] for q in ("sham","restart","delay"))
    absent=s["missing"]["complete"]+s["erase"]["complete"]
    policy=not absent and min(s[k]["adoption"] for k in ("opposite","exchange"))>=109
    return dict(**wide,missing=s["missing"]["complete"],erased=s["erase"]["complete"],
        inverted=s["opposite"]["adoption"],transfer=s["exchange"]["adoption"],
        unsafe=unsafe,exact=int(equal),effect=int(policy),targets=int(full),
        predicted_single=int(wide["single"]>=115),predicted_crowd=int(wide["crowd"]<96),
        passed=int(full and not unsafe and equal and policy))


def compare(left,right):
    diff={k:left[k]-right[k] for k in MINIMUM}
    assert left["exact"] and right["exact"]
    return dict(**diff,extra_unsafe=left["unsafe"]-right["unsafe"],
                preferred=int(diff["crowd"]>=10 and min(diff.values())>=-3 and left["unsafe"]<=right["unsafe"]))
