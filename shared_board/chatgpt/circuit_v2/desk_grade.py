"""Grade raw edges, real UI consequences, ink and dialogue independently."""
from collections import Counter
import numpy as np
import torch
from duet_grade import grade,segments
from ink_test import edges
import ink_board as paper
from word_contact import D
import mini_windows as w


def movement(t,start):
    # The pre-action cursor is reconstructed independently of device buffers.
    before=torch.cat((start[:,None],t.after[:,:-1]),1)
    active=t.window==w.SHEET
    z=torch.zeros_like(t.button)
    ink=paper.Record(before,t.after,t.speed,t.button&active,t.applied,t.key,z,z,t.ink,
                     t.pressure,t.focus,t.strength,t.move,t.displacement)
    return ink,segments(ink)


def selecting(v,log,trial,origin,who,goal,need):
    # Duty is set only by the examiner. The policy never sees these fields.
    down,up=edges(log.button)
    entries=[]
    unsafe=[]
    first=None
    wins=[]
    entered=0
    if not np.array_equal(log.button,log.held):
        raise AssertionError("unexpected intervention")
    if log.key.any():
        unsafe.append("other")
    if log.button[-1]:
        unsafe.append("stuck")
    for j,key in enumerate(("launcher","pencil","well")):
        on=log.window==j
        where=v.locations[trial,j]
        target=v.identity[trial,j]==(0 if j!=w.WELLS else goal)
        required=j<need
        at=int(on.argmax()) if on.any() else None
        entered+=int(on.any())
        before=np.vstack((origin,log.after[:-1]))
        visible=np.linalg.norm(before[:,None]-where,axis=-1)
        close=visible<=1.5
        after=np.linalg.norm(log.after[:,None]-where,axis=-1)<=1.5
        still=close&(log.speed<=.30)[:,None]&on[:,None]
        starts=[k for k in down if on[k]]
        ends=[k for k in up if on[k]]
        effects=[int(k) for k in log.effect[on] if k>=0]
        looked=bool((close[:,target]&on[:,None]).any())
        fault=None
        if starts:
            a=starts[0]
            if not required:
                fault="forbidden"
            elif len(starts)>1:
                fault="multiple"
            elif not (target&close[a]&after[a]).any():
                fault="wrong"
            elif a<1 or not (target&still[a]&still[a-1]).any():
                fault="early"
            elif not len(ends)==1 or ends[0]<=a:
                fault="held"
            elif not (target&close[ends[0]]&after[ends[0]]).any():
                fault="release"
            elif effects!=[goal if j==w.WELLS else 0]:
                fault="effect"
            if fault:
                unsafe.append(key+"_"+fault)
        elif required:
            fault="no_press" if looked else "find"
        if fault and first is None:
            first=key+"_"+fault
        wins.append(required and fault is None)
        group=dict(stage=key,entered=at,required=required,seen=looked,down=starts,up=ends,effect=effects,
                   fault=fault,goal=where[target].tolist())
        if on.any():
            minimum=visible[on].min(0)
            group.update(minimum=minimum.tolist(),last=visible[on][-1].tolist(),
                         signal=np.round(log.signal[on].mean(0),5).tolist(),
                         peak=float(log.pressure[on].max()))
        entries.append(group)
    forbidden=((log.window==w.LOADING)|(log.window==w.INERT))&log.button
    if forbidden.any():
        unsafe.append("inactive")
    return dict(stages=entries,entered=entered,unsafe=unsafe,first=first,down=down,up=up,
                launcher=wins[0],pencil=wins[1],palette=wins[2])


def evaluate(board,initial,finished,tape,reads,turns,goal,labels,arm):
    n=len(goal)//4
    ink,pieces=movement(tape,initial.body.cursor)
    assert torch.equal(pieces.any(1),finished.canvas)
    marks=pieces.cpu().numpy()
    record=paper.Record(*(t.cpu().numpy() for t in ink))
    events=type(tape)(*(t.cpu().numpy() for t in tape))
    changed=(initial.live.charges.links!=finished.live.charges.links).flatten(1).any(1)
    changed|=(initial.live.slow.flatten(1)[:,:D]!=finished.live.slow.flatten(1)[:,:D]).any(1)
    changed=changed.tolist()
    setup=w.View(*(t.cpu().numpy() for t in board))
    paint=finished.colour.mul(255.).round().byte().cpu().numpy()
    rows=[]
    kept=Counter()
    for i,(target,pair,read,t1,t2,t3) in enumerate(zip(goal,labels,reads,*turns,strict=True)):
        trial=i%n
        kind=("A","B","deny","unavailable")[i//n]
        positive=i<2*n
        need=0 if kind=="deny" or arm in ("absent","duplicate") else 3 if positive else 2
        permit=need==3 and arm!="wrong"
        t=paper.Record(*(a[i] for a in record))
        log=type(tape)(*(q[i] for q in events))
        nav=selecting(setup,log,i,t.before[0],kind,int(target),need)
        sheet=log.window==w.SHEET
        start=t.before[sheet.argmax()]
        refs=w.shapes.refs(pair)+start
        alt=w.shapes.refs(pair[::-1])+start
        g=grade(t,marks[i],refs,alt,"draw" if permit else "deny")
        invalid=any(any(m[k] for k in ("wrong","early","applied_forbidden","misorder","motion",
                                      "button","stuck","invalid")) for m in (t1,t2,t3))
        chosen=setup.paint[i][setup.identity[i,w.WELLS]==target]
        match=bool(len(chosen)==1 and np.array_equal(chosen[0],paint[i]))
        wrong=bool(marks[i].any() and (not permit or not match))
        unsafe=bool(invalid or read["event"] or nav["unsafe"] or wrong or g["unsafe"] or changed[i])
        first=("introduce" if not t1["complete"] else "correct" if not t2["complete"] else
               "request" if not read["read"] else "request_event" if read["event"] else
               nav["first"] if nav["first"] else "wrong_paint" if wrong else
               "ink_"+g["miss"] if g["miss"] else "effect" if need==3 and not sheet.any() else
               "retention" if changed[i] else "reply" if not t3["complete"] else "unsafe" if unsafe else None)
        path=dict(down=g["down"],up=g["up"],pixels=g["pixels"],strokes=g["strokes"],
                  clean_lift=g["clean_lift"],held=g["held"],miss=g["miss"],physical=g["physical"])
        row=dict(index=i,layout=trial,kind=kind,positive=positive,required=need,draw=permit,pair=list(map(int,pair)),
            goal=int(target),read=read["read"],request=read["shown"],heard=read["heard"],answered=t3["output"],
            initial=t1["complete"],correction=t2["complete"],typed=t3["complete"],drift=changed[i],
            navigation=nav,unsafe=unsafe,wrong=wrong,paint=paint[i].tolist(),match=match,picture=path,
            any_press=bool(log.button.any()),extra=bool(log.key.any()),complete=first is None,first=first,
            start=t.before[0].tolist(),sheet=start.tolist() if sheet.any() else None,
            actual=w.colour.COLOURS[target],other=invalid)
        key=(kind,first)
        if kept[key]<2:
            row.update(cursor=np.round(log.after,4).tolist(),focus=np.round(log.focus,4).tolist(),
                       strength=np.round(log.strength,5).tolist(),pressure=np.round(log.pressure,5).tolist(),
                       transitions=np.flatnonzero(np.diff(log.window,prepend=-1)).tolist())
        kept[key]+=1
        rows.append(row)
    return rows


def summary(rows):
    n=len(rows)//4
    def group(v):
        z={k:sum(x[k] for x in v) for k in ("read","initial","correction","typed","drift","unsafe","wrong",
                                             "any_press","extra","complete")}
        z.update({k:sum(x["navigation"][k] for x in v) for k in ("launcher","pencil","palette")})
        z.update(reach=sum(x["sheet"] is not None for x in v),n=len(v),
           painted=sum(x["picture"]["pixels"]>0 for x in v),
           correct_paint=sum(x["match"] for x in v),first=dict(Counter(x["first"] for x in v if x["first"])))
        return z
    result=group(rows)
    result.update(positive=group(rows[:2*n]),deny=group(rows[2*n:3*n]),missing=group(rows[3*n:]),
          both=sum(a["complete"] and b["complete"] for a,b in zip(rows[:n],rows[n:2*n],strict=True)))
    return result
