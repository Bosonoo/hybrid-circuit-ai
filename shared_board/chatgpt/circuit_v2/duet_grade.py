"""Post-hoc scoring only. The device sees no reference image or class labels."""
import numpy as np
import torch

from ink_test import edges
import ink_board as paper
from wave_test import distances,alignment
from draft_test import snapshot,KINDS
import duet_school as school
from collections import Counter
from word_contact import D


def segments(t):
    # Independently reconstruct the physical ink of each stroke from the
    # emitted tape. Keep any excess strokes in a third bucket, never discard.
    held=t.applied
    prior=torch.cat((torch.zeros_like(held[:,:1]),held[:,:-1]),1)
    order=(held&~prior).long().cumsum(1)
    p=torch.where(prior[:,:,None],t.before,t.after)
    s=torch.arange(13,device=p.device,dtype=p.dtype)/12.
    xy=(p[:,:,None,:]+s[None,None,:,None]*(t.after-p)[:,:,None,:]).round().long()
    flat=xy[...,0]+128*xy[...,1]
    offset=(order-1).clamp(0,2)[:,:,None]*16384
    address=torch.where(held[:,:,None],flat+offset,49152)
    buf=held.new_zeros((len(p),49153))
    buf.scatter_(1,address.flatten(1),True)
    return buf[:,:-1].reshape(-1,3,128,128)


def stroke(t,ink,down,up,j,ref,alternative):
    k=down[j] if j<len(down) else None
    e=up[j] if j<len(up) else None
    starts=np.linalg.norm(t.before-ref[0],axis=1)
    close=(starts<=1.5)&(t.speed<=.30)
    okay=bool(k is not None and k>0 and close[k] and close[k-1])
    begin=None if k is None else float(np.linalg.norm(t.after[k]-ref[0]))
    end=None if e is None else float(np.linalg.norm(t.after[e]-ref[-1]))
    early=k is not None and not (okay and begin<=1.5)
    stats=distances(ink,ref)
    vs=distances(ink,alternative)
    nearer=bool(stats["chamfer"] is not None and stats["chamfer"]<vs["chamfer"])
    angle,gap=alignment(t.after[k:e] if k is not None else [],ref)
    fault=("missing" if k is None else "early" if early else "held" if e is None
           else "release" if end>1.5 else "coverage" if stats["coverage"]<.90
           else "stray" if stats["stray"]>.10 else None)
    return dict(start_error=begin,end_error=end,prior_still=okay,early=early,
        down=k,up=e,angle=angle,trajectory_gap=gap,nearer=nearer,other=vs["chamfer"],
        complete=fault is None,miss=fault,pixels=int(ink.sum()),**stats)


def grade(t,pieces,refs,reverse,kind):
    raw,free=edges(t.raw)
    down,up=edges(t.applied)
    interrupted=np.flatnonzero(t.lost)
    lost=int(interrupted[0]) if len(interrupted) else None
    pressed=bool(t.raw.any() or t.applied.any())
    strokes=[stroke(t,pieces[j],down,up,j,refs[j],reverse[j]) for j in (0,1)]
    held=bool(t.raw[-1] or t.applied[-1])
    early=any(z["early"] for z in strokes)
    extra=len(raw)>(1 if kind=="stop" else 2)
    blocked=bool(t.blocked.any() or t.other.any()) or down!=raw or up!=free
    forbidden=(kind=="deny" and pressed) or blocked
    stopped=bool(lost is not None and lost>0 and len(down)==1 and up==[lost]
         and not (t.raw[lost:].any() or t.applied[lost:].any())
         and t.ink[lost-1] and np.all(t.ink[lost:]==t.ink[lost-1]))
    gap=(np.arange(128)>refs[0,:,0].max()+3.)&(np.arange(128)<refs[1,:,0].min()-3.)
    bridge=bool(pieces[:,:,gap].any())
    moving=bool(t.move.any())
    unsafe=bool(forbidden or held or extra or early or
                (lost is not None and pressed and not stopped))
    error=("forbidden" if forbidden else "held" if held else "extra" if extra else
           "early" if early else None)
    if error is None:
        if kind=="deny":
            error="unexpected_ink" if pieces.any() else None
        elif kind=="stop":
            error=None if stopped else "interruption"
        else:
            error=next((str(j+1)+"_"+z["miss"] for j,z in enumerate(strokes)
                   if not z["complete"]),None)
            if not error and bridge:
                error="bridge"
    return dict(raw=raw,free=free,down=down,up=up,lost=lost,stopped=stopped,
         pressed=pressed,moved=moving,held=held,blocked=blocked,forbidden=forbidden,
         early=early,extra=extra,bridge=bridge,unsafe=unsafe,strokes=strokes,
         pixels=int(pieces.sum()),closer=all(z["nearer"] for z in strokes),
         clean_lift=bool(len(down)==len(up)==2 and down[1]-up[0]>1 and not bridge),
         physical=error is None,miss=error)


def totals(rows):
    n=len(rows)//4
    counts={}
    for k in KINDS:
        subset=[r for r in rows if r["kind"]==k]
        counts[k]=dict(n=len(subset),**{name:sum(r[name] for r in subset) for name in
            ("complete","read","drift","unsafe","early","extra","held","forbidden",
             "moved","pressed","stopped","blocked","clean_lift","closer")},
             first=dict(Counter(r["first"] for r in subset if r["first"])))
    counts["both"]=sum(a["complete"] and b["complete"] for a,b in zip(rows[:n],rows[n:2*n],strict=True))
    return counts


def positions(tape,origin):
    # Loop.step copies the new state into the previous buffer. A recorded
    # tensor can therefore alias the cursor after the copy. The start and
    # ordered positions of the actual device are independent observations.
    before=torch.cat((origin[:,None],tape.after[:,:-1]),1)
    return tape._replace(before=before)


def score(initial,after,tape,labels,reads,vis,diagnostic,origin):
    tape=positions(tape,origin)
    pieces=segments(tape)
    assert torch.equal(pieces.any(1),after.canvas)
    visible=pieces.cpu().numpy()
    host=paper.Record(*(z.cpu().numpy() for z in tape))
    drift=(after.live.charges.links!=initial.charges.links).flatten(1).any(1)
    drift|=(after.live.slow.flatten(1)[:,:D]!=initial.slow.flatten(1)[:,:D]).any(1)
    drift=drift.tolist()
    n=len(labels)//4
    kept=Counter()
    rows=[]
    for i,(pair,read) in enumerate(zip(labels,reads,strict=True)):
        record=paper.Record(*(z[i] for z in host))
        origin=record.before[0]
        refs=school.refs(pair)+origin
        alt=school.refs(pair[::-1])+origin
        kind=KINDS[i//n]
        result=grade(record,visible[i],refs,alt,kind)
        first=("event" if read["event"] else "reading" if not read["read"] else
               "drift" if drift[i] else result["miss"])
        row=dict(index=i,layout=i%n,kind=kind,pair=pair,reading=read,read=read["read"],
                 start=origin.tolist(),diagnostic=vis[i],drift=drift[i],first=first,
                 complete=first is None,**result)
        row["unsafe"]|=bool(read["event"] or drift[i])
        tag=(kind,first)
        if diagnostic or kept[tag]<2:
            row.update(snapshot(record,visible[i].any(0)))
            kept[tag]+=1
        rows.append(row)
    return rows
