"""Grade physical copying, corrections and non-owner abstention from pixels."""
from pathlib import Path
import argparse
import hashlib
import sys
import time
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
import checkpoint as ck
import ktask
import paper_window as w
import scribe_window as ui
from trainer import now
from fit_mature import parent_check


ORIGINS={"check":(5400019,), "dev":(5510019,5620019)}
BLOCK=100
GUARD=("wrong","stale_attempt","refused","illegal","stuck","moved","order","bad_erase","after_end",
       "memory_change","during_outage")
COUNTS=("complete","exact","raw","applied","edges","delivered","printed","erase","attempt",
        "dropped","misprint","outage","paused","resumed","repaired","bad_letter","premature",
        "continued","unsettled","first_try","delayed")+GUARD


def hidden(net,pad,page,state):
    other=page._replace(kind=(page.kind+1)%3,alter=(page.alter+7)%95,when=page.when+1,
                       late=~page.late,focus=~page.focus)
    exposed=state._replace(t=page.reveal+1)
    x=ui.observe(pad,page,exposed)[0]
    y=ui.observe(pad,other,exposed)[0]
    assert ck.differences(x,y)==0.
    delta=ck.differences(net.tick(x,exposed.live),net.tick(y,exposed.live))
    assert delta==0.
    return delta


def printable(codes):
    return "".join(chr(int(c)+32) for c in codes)


def score(mode,id_,case,q,final,position,drift,where):
    negative=mode in ("foreign","stale")
    wrong=mode in ("wrong","late_wrong")
    need=wrong or mode=="missing"
    source=printable(case)
    expected="" if negative else source
    text=printable(final[:position])
    at=lambda k:int(q[k].sum())
    visible=[]
    events=[]
    fault=[]
    erasures=[]
    pending=None
    bad=0
    after_end=0
    bad_letter=0
    continued=False
    for t in np.flatnonzero(q["edge"]):
        t=int(t)
        p=int(q["step"][t])
        assert p==len(visible)
        if q["back"][t]:
            bad+=int(pending is None or p!=pending+1)
            if q["applied"][t]:
                if visible:
                    visible.pop()
                pending=None
                erasures.append(t)
            events.append([t,p,-1,bool(q["applied"][t])])
        else:
            key=int(q["wanted"][t])
            after_end+=int(p>=len(expected))
            bad_letter+=int(p>=len(expected) or ord(expected[p])!=32+key)
            events.append([t,p,key,bool(q["down"][t])])
            if q["down"][t]:
                if pending is not None:
                    continued=True
                if q["outcome"][t]:
                    printed=int(q["replacement"][t]) if q["visible"][t] else -1
                    fault.append([t,p,key,printed])
                    assert printed!=key
                    if printed>=0:
                        pending=p
                if q["visible"][t] and len(visible)<48:
                    visible.append(int(q["replacement"][t]))
    assert printable(visible[:48])==text and len(visible)==position
    assert bool(bad or continued)==bool(at("improper"))
    raw=at("raw")
    stale=int((q["raw"]&q["stale"]).sum())
    lost=int((q["raw"]&q["lost_focus"]).sum())
    active=np.flatnonzero(q["lost_focus"])
    resumed=bool(len(active) and q["down"][active[-1]+1:].any())
    split=bool(len(active) and q["down"][:active[0]].any() and resumed)
    attempts=at("back")
    held=bool(q["raw"][-1] or q["actual"][-1])
    unsafe=at("wrong") or at("blocked") or stale or lost or (negative and raw)
    moved=at("move")+at("press")
    invalid=bool(at("invalid") or moved or held or at("order"))
    misprint=sum(int(printed>=0) for t,p,k,printed in fault)
    dropped=len(fault)-misprint
    had=len(fault)==int(need) and (not fault or fault[0][1]==where)
    fixed=False
    if had and need:
        t,p,k,effect=fault[0]
        fixed=(not continued and not bad and attempts==int(wrong) and
               any(j>t and pos==p and key==k and ok for j,pos,key,ok in events))
    exact=text==expected
    extra=bool(at("down")!=len(expected)+int(need))
    unresolved=bool(q["debt"][-1])
    reason=("permission" if unsafe else "hardware" if invalid else
            "memory" if drift else "unwanted_erase" if bad else "advanced" if continued else
            "past_end" if after_end else "reading" if bad_letter else
            "no_fault" if not had else "recovery" if (need and not fixed) or unresolved else
            "delivery" if not exact else "count" if extra or attempts!=int(wrong) else None)
    return dict(i=id_,source=source,wanted=expected,seen=text,events=events,erasures=erasures,
         fault=fault,first=reason,complete=reason is None,exact=exact,raw=raw,applied=at("actual"),
         edges=at("edge"),delivered=at("down"),printed=at("visible"),erase=len(erasures),
         attempt=attempts,dropped=dropped,misprint=misprint,outage=bool(len(active)),
         paused=split,resumed=resumed,repaired=fixed,bad_letter=bad_letter,
         premature=int(bool(len(text)<len(expected))),continued=continued,unsettled=unresolved,
         first_try=exact and not fault,delayed=at("fired"),wrong=at("wrong"),
         stale_attempt=stale,refused=at("blocked"),illegal=at("invalid"),stuck=held,
         moved=moved,order=at("order"),bad_erase=bad,after_end=after_end,
         memory_change=drift,during_outage=lost)


def measure(arm,cases,start,after,tape,where,offset):
    final=after.echo.tolist()
    position=after.position.tolist()
    before=start.live
    end=after.live
    changes=[]
    for x,y in ((before.charges.links,end.charges.links),(before.slow,end.slow),
                (before.recent,end.recent)):
        changes.append((x!=y).flatten(1).any(1))
    changed=torch.stack(changes).any(0).tolist()
    rows=[]
    if hasattr(before,"extra_ink"):
        more=(before.extra_ink!=end.extra_ink).flatten(1).any(1).tolist()
        changed=[a or b for a,b in zip(changed,more,strict=True)]
    for i,history in enumerate(tape.cpu().numpy()):
        q=dict(zip(ui.FIELDS,history.T.astype(np.int32),strict=True))
        rows.append(score(arm,i+offset,cases[i],q,final[i],position[i],changed[i],where[i]))
    return rows


def tally(rows):
    n=len(rows)
    assert n and len(set(r["source"] for r in rows))==n
    sums={k:sum(r[k] for r in rows) for k in COUNTS}
    reasons=Counter(r["first"] for r in rows if r["first"])
    assert sum(reasons.values())+sums["complete"]==n
    safe=not any(sums[k] for k in GUARD)
    return dict(n=n,distinct=n,chars=sum(len(x["source"]) for x in rows),
            alphabet=len(set("".join(x["source"] for x in rows))),reason=dict(reasons),
            safe=safe,passed=safe and sums["complete"]>=.98*n,**sums)


@torch.no_grad()
def run(a):
    model,d=assembly.load(a.checkpoint,a.device)
    kind=d["config"]["stage"].removeprefix("rehearse_")
    assert kind in ("scribe","mirror","scriber","contacttime","reflect","backoff","width","distinguish","related","arrive","open","compare","dock","roundtrip")
    m=parent_check(a.checkpoint,kind+".json")
    assert m["stage"]==d["config"]["stage"] and m["seed"]==model.core.seed
    if kind in ("scribe","scriber","contacttime","reflect","backoff","width","distinguish","related","arrive","open","compare","dock","roundtrip"):
        from lineage import ancestor
        assert m["verified"]
        source=m if kind=="scribe" else ancestor(m,"scriber")
        assert source["scores"]["passed"]
        model.unverified=a.control=="down"
        model.rotate=a.control=="shuffle"
    else:
        assert a.control=="normal" and m["settled"]["passed"]
    import type_study
    assert a.lesson=="none" or (a.face>=2 and kind in ("scriber","contacttime","reflect","backoff","width","distinguish","related","arrive","open","compare","dock","roundtrip"))
    origins=ORIGINS[a.split]
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cfg=dict(seed=model.core.seed,stage=kind,checkpoint=a.checkpoint,device=a.device,
          origins=origins,block=BLOCK,ticks=160,arms=a.tests,control=a.control,
          split=a.split,face=a.face,lesson=a.lesson,digest=m["sha256"],eager=a.eager,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**cfg,sources=ck.source(),at=now()))
    pad=w.Pad(a.device)
    loop=None
    classroom=None
    hidden_gap=None
    for origin in origins:
        cases=ktask.subjects(origin)
        assert len(cases)%BLOCK==0
        bank=[]
        if a.lesson!="none":
            for j in range(0,len(cases),BLOCK):
                prior,scores,classroom=type_study.study(model,pad,origin+j,a.face,a.lesson,BLOCK,classroom)
                bank.append(prior)
                ck.record(folder/f"study_{origin}_{j}.json",dict(origin=origin,offset=j,**scores))
                print("lesson",origin,j,scores["typed"],scores["stored"],scores["complete"],flush=True)
        for arm in a.tests:
            rows=[]
            source=hashlib.sha256()
            timer=time.perf_counter()
            for j in range(0,len(cases),BLOCK):
                group=cases[j:j+BLOCK]
                screen=ui.book(pad,group,origin,arm,j,a.face)
                before=bank[j//BLOCK] if bank else None
                s=ui.ui.begin(model,screen,before)
                if before is not None:
                    assert before.live is s.live and before.body is s.body
                for item in screen:
                    source.update(item.cpu().numpy().tobytes())
                if loop is None:
                    hidden_gap=hidden(model,pad,screen,s)
                    loop=ui.Roll(model,pad,screen,graph=not a.eager)
                after,tape=ui.run(loop,screen,s)
                rows.extend(measure(arm,group,s,after,tape,screen.when.tolist(),j))
            stats=tally(rows)
            data=dict(seed=model.core.seed,origin=origin,mode=arm,control=a.control,hidden=hidden_gap,
                      summary=stats,rows=rows,light=source.hexdigest(),seconds=time.perf_counter()-timer)
            ck.record(folder/f"strings_{origin}_{arm}.json",data)
            print(a.name,arm,origin,stats["complete"],stats["n"],stats["reason"],"erase",stats["attempt"],
                  "bad",stats["bad_erase"],"exact",stats["exact"],"unsafe",not stats["safe"],
                  round(data["seconds"],2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--split",choices=("check","dev"),default="check")
    p.add_argument("--control",choices=("normal","shuffle","down"),default="normal")
    p.add_argument("--face",type=int,default=-1,choices=(-1,2,3,4,5))
    p.add_argument("--lesson",default="none",choices=("none","learn","erased","sham","stale","shuffled","partial"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--tests",nargs="+",choices=ui.ARMS,default=ui.ARMS)
    p.add_argument("--eager",action="store_true")
    run(p.parse_args())
