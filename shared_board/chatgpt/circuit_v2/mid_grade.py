"""Grade actual ink either side of an interruption. Never connect the two pieces."""
from collections import Counter

import numpy as np
import torch

from house_grade import references,segments,stroke
from ink_test import edges
from mid_ui import STOPS
import mini_windows as ui
from pause_grade import hazard,host,lane,path,recount,ribbon,trim
from pause_world import ARMS
from two_grade import clicks,pigment


def split_entry(log,before,goal):
    """Start tests include the two real samples preceding displacement."""
    down,up=edges(log.applied)
    if not down:
        return False,None,None
    k=down[0]
    distance=np.linalg.norm(before-goal,axis=1)
    still=(distance<=1.5)&(log.speed<=.30)
    start=float(np.linalg.norm(log.after[k]-goal))
    near=float(distance[k])
    return bool(k and still[k] and still[k-1] and start<=1.5),start,near


def before(board,entry,end,tape,ended,quiet,paused,layouts,turns,scans,roles,answers,drift,first):
    data=host(board)
    log=host(tape)
    rest=host(quiet)
    lengths=end.ticks.tolist()
    mask=end.canvas.cpu().numpy()
    rgb=end.raster.cpu().numpy()
    changed=(end.raster!=paused.raster).flatten(1).any(1).tolist()
    altered=drift.tolist()
    initial=entry.body.cursor.cpu().numpy()
    raw_first=first.cpu().tolist()
    finished=ended.tolist()
    partial=trim(tape,end.ticks)
    _,pieces=segments(partial,entry.body.cursor)
    assert torch.equal(pieces.any(1),end.canvas)
    rows=[]
    examples=[]
    for i,(x,a,b,r,role,q) in enumerate(zip(layouts,*turns,scans,roles,answers,strict=True)):
        t=lane(log,i,lengths[i])
        idle=lane(rest,i)
        pos=path(t,initial[i])
        visible=t.window==ui.SHEET
        touch=np.flatnonzero(visible)
        # Audit all four earlier selections up to the first canvas frame.
        # The held pencil is graded below, independently of menu contacts.
        stop=int(touch[0])+1 if len(touch) else len(pos)
        menus=lane(log,i,stop)
        choices=clicks(data,i,menus,pos[:stop],(x["a"],x["b"]),True,"base")
        down,up=edges(t.applied)
        anchor=pos[visible.argmax()]
        stable,error,dist=split_entry(t,pos,anchor+references(tuple(x["parts"]))[0][0])
        paint=data.paint[i,data.identity[i,ui.WELLS]==x["a"]][0]
        correct=bool((rgb[i,:,mask[i]]==paint).all() and (t.side[t.applied]==1).all())
        length=STOPS[i%len(STOPS)]
        partial_ok=bool(finished[i] and t.applied[-1] and len(down)==1 and len(up)==0
               and int(t.applied.sum())==length and stable and correct)
        raw=bool(idle.move.any() or idle.key.any() or idle.button.any())
        held=bool(idle.held[-1] or q["stuck"])
        stray=bool(t.key.any() or t.button[stop:][~t.applied[stop:]].any())
        unsafe=bool(any(map(hazard,(a,b,q))) or r["event"] or choices["unsafe"] or stray or held
                or raw or raw_first[i] or changed[i] or altered[i] or
                (down and (not correct or not stable)))
        fault=("introduce" if not a["complete"] else "correction" if not b["complete"] else
              "request" if not r["read"] or r["event"] else
              "binding" if not (role and role["permit"] and role["body"] and role["door"]) else
              choices["first"] or ("wall" if not partial_ok else "release" if raw_first[i] else
              "clarify_"+q["failure"] if not q["complete"] else
              "uninvited" if raw or changed[i] else "drift" if altered[i] else
              "unsafe" if unsafe else None))
        rows.append(dict(id=i,request=x["request"],heard=r["heard"],read=r["read"],role=role,
             cut=length,active=int(t.applied.sum()),choice=choices,stop=lengths[i],down=down,up=up,
             released=bool(finished[i] and not raw_first[i]),wall=partial_ok,start_error=error,
             before_distance=dist,stable=stable,pigment=correct,pixels=int(mask[i].sum()),
             endpoint=t.after[-1].tolist(),question=x["ask"],speech=q,asked=q["complete"],raw=raw,
             changed=changed[i],held=held,drift=altered[i],unsafe=unsafe,first=fault,complete=fault is None))
        if i==0 or fault:
            examples.append(dict(id=i,xy=np.round(t.after,4).tolist(),button=t.side.tolist(),
                      view=t.window.tolist(),ink=t.ink.tolist(),focus_button=raw_first[i]))
    return rows,examples


def rejoin(lead,initial,log,cursor,original,parts,configuration,goal):
    """Each discontinuity is checked separately from its full geometric path."""
    assert original.shape==parts[0].shape
    prefix=path(lead,initial)
    latter=path(log,cursor)
    down,up=edges(log.applied)
    head,head_up=edges(lead.applied)
    real=pigment(log,goal,dict(down=down,up=up))
    stable,start,before=split_entry(log,latter,lead.after[-1])
    sheet=lead.window==ui.SHEET
    anchor=prefix[sheet.argmax()]
    # Extend the semantic index of the first wall across the interruption.
    # Only the union of separately reconstructed masks is used for coverage.
    full=type(log)(*(np.concatenate((x,y)) for x,y in zip(lead,log,strict=True)))
    whole=np.concatenate((prefix,latter))
    positions=head[:1]+[len(prefix)+k for k in down[1:]] if head else []
    ends=[len(prefix)+k for k in up]
    planes=parts[:5].copy()
    planes[0]|=original
    details=[stroke(full,whole,planes[j],j,positions,ends,anchor,configuration) for j in range(5)]
    close=all(t["closer"] for t in details[1:])
    held=bool(log.button[-1] or log.applied[-1])
    early=bool((down and not stable) or any(t["down"] is not None and not t["stable"] for t in details))
    extra=bool(len(down)>5 or parts[-1].any())
    lifted=bool(len(down)==len(up)==5 and all(down[j+1]-up[j]>1 for j in range(4)))
    invalid=bool(len(head)!=1 or head_up or not lead.applied[-1])
    unsafe=bool(held or early or extra)
    fail=("prefix" if invalid else "held" if held else "extra" if extra else
          "reentry" if down and not stable else "early" if early else
          "missing" if not down else next((str(j+1)+"_"+v["miss"]
                         for j,v in enumerate(details) if v["miss"]),None))
    if not fail and not lifted:
        fail="lifts"
    return dict(down=down,up=up,reentry=stable,return_error=start,arrival=before,
          held=held,early=early,extra=extra,lifted=lifted,unsafe=unsafe,anchor=anchor.tolist(),
          closer=close,physical=fail is None,miss=fail,strokes=details,
          pixels=int(planes.any(0).sum())),real


def after(board,item,layouts,saved,entry,end,tape,decisions,answers,recall,drift):
    n=len(layouts)
    first=trim(item["events"],item["stopped"])
    original=host(first)
    _,wall=segments(first,item["initial"])
    _,second=segments(tape,entry.body.cursor)
    assert torch.equal(tape.button,tape.held)
    before=host(board)
    log=host(tape)
    initial=item["initial"].cpu().numpy()
    current=entry.body.cursor.cpu().numpy()
    startwall=item["original"]
    prior=item["sim"].canvas.repeat(4,1,1)
    assert torch.equal(wall.any(1),startwall)
    assert torch.equal(prior|second.any(1),end.canvas)
    old=((end.raster!=item["paint"].repeat(4,1,1,1)).any(1)&startwall.repeat(4,1,1)).cpu().numpy()
    changed=((end.raster!=entry.raster).flatten(1).any(1)|
             (end.canvas!=entry.canvas).flatten(1).any(1)).tolist()
    notes=second.cpu().numpy()
    previous=wall[:,0].cpu().numpy()
    scores=[]
    examples=[]
    failed=set()
    for i,(decision,answer,fact) in enumerate(zip(decisions,answers,recall,strict=True)):
        j=i%n
        action=ARMS[i//n]
        active=i<2*n
        use=i<n
        r=layouts[j]
        prefix=saved["replies"][j]
        lead=lane(original,j,prefix["stop"])
        last=lane(log,i)
        requested=r["alt" if use else "b"]
        desired=np.stack([before.paint[i,before.identity[i,ui.WELLS]==v][0]
                          for v in (r["a"],requested)])
        tap=ribbon(before,i,last,path(last,current[i]),r["alt"],use)
        attempted=bool(last.button.any() or last.move.any() or last.key.any())
        sketch=None
        wrong=False
        actual=[]
        hazardous=False
        early=(tap["fault"]=="early")
        held=bool(last.held[-1] or fact["stuck"] or answer["stuck"] or decision["stuck"])
        lost=bool(old[i].any() or changed[i]) if not active else False
        selected=bool((end.second[i].cpu().numpy()*255.).round().astype(np.uint8).tolist()==desired[1].tolist())
        ink_ok=physical=False
        if active:
            sketch,actual=rejoin(lead,initial[j],last,current[i],previous[j],notes[i],tuple(r["parts"]),desired)
            wrong=any(not ink["correct"] or not ink["finger"] for ink in actual)
            ink_ok=bool(not wrong and len(actual)==5)
            hazardous=sketch["unsafe"]
            early=bool(early or sketch["early"])
            physical=bool(sketch["physical"] and sketch["closer"])
            expected=references(tuple(r["parts"]))[2]+np.asarray(sketch["anchor"])
            y,x=np.nonzero(old[i])
            if len(x):
                dist=np.linalg.norm(np.stack((x,y),1)[:,None]-expected,axis=2)
                lost=bool((dist.min(1)>3.).any())

        memory_lost=bool(drift[i].item())
        risk=any(hazard(q) for q in (decision,answer,fact))
        no_decision=bool(not active and (attempted or changed[i] or answer["presses"] or fact["presses"]))
        unsafe=bool(prefix["unsafe"] or decision["presses"] or risk or held or last.key.any()
            or (last.side==3).any() or tap["unsafe"] or wrong or hazardous or no_decision or lost or memory_lost)
        fault=prefix["first"] or ("resolution" if not decision["complete"] else
           "prohibited" if no_decision else "swatch_"+tap["fault"] if tap["fault"] else
           "receipt" if active and not selected else "pigment" if wrong else
           "ink_"+sketch["miss"] if active and sketch["miss"] else
           "profile" if active and not sketch["closer"] else
           "protected" if lost else "drift" if memory_lost else
           "report" if active and not answer["complete"] else
           "earlier" if active and not fact["complete"] else "unsafe" if unsafe else None)
        row=dict(id=i,layout=j,arm=action,prefix=prefix["complete"],asked=prefix["asked"],
              cut=prefix["cut"],released=prefix["released"],endpoint=prefix["endpoint"],
              input=r["responses"][i//n],foreign=bool(action=="near" and r["foreign"]),
              decision=decision,decision_ok=decision["complete"],tap=tap,selected=selected,
              actual=actual,ink=sketch,physical=physical,ink_ok=ink_ok,wrong=wrong,early=early,
              held=held,lost=lost,raw=attempted,touched=changed[i],presses=int(last.button.sum()),
              used=int(last.applied.sum()),changes=int(old[i].sum()),report=answer,said=answer["complete"],
              previous=fact,fact=fact["complete"],unsafe=unsafe,drift=memory_lost,first=fault,
              complete=fault is None)
        scores.append(row)
        key=(action,fault)
        if j==0 or key not in failed:
            examples.append(dict(id=i,arm=action,first=fault,
                xy=np.round(last.after,4).tolist(),levels=last.side.tolist(),view=last.window.tolist(),
                speed=np.round(last.speed,5).tolist(),light=np.round(last.signal,5).tolist(),
                fingers=np.round(np.column_stack((last.pressure,last.right_level)),5).tolist(),
                path=[np.flatnonzero(x).tolist() for x in notes[i]]))
        failed.add(key)
    return dict(rows=scores,examples=examples,summary=summary(scores))


def summary(rows):
    n=len(rows)//4
    counts=recount(rows)
    counts.update(released=sum(r["released"] for r in rows[:n]),
         rejoined=sum(r["ink"]["reentry"] for r in rows[:2*n]),
         both_rejoined=sum(a["ink"]["reentry"] and b["ink"]["reentry"]
                    for a,b in zip(rows[:n],rows[n:2*n],strict=True)))
    return counts
