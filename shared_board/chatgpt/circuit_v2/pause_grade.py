"""Score origin-labelled visits without supplying state to the transition."""
from collections import Counter

import numpy as np
import torch

from house_grade import drawing,stroke,segments
from ink_test import edges
import mini_windows as ui
from pause_ui import RIBBON
from pause_world import ARMS
from two_grade import clicks,pigment


def host(obj):
    return type(obj)(*(x.detach().cpu().numpy() for x in obj))


def lane(tape,i,n=None):
    return type(tape)(*(x[i,:n] for x in tape))


def path(tape,initial):
    return np.concatenate((initial[None],tape.after[:-1]))


def hazard(row):
    return any(row[k] for k in ("early","wrong","applied_forbidden","misorder","motion",
                                  "button","stuck","invalid"))


def before(board,entry,end,tape,ended,quiet,paused,layouts,turns,scans,roles,answers,drift):
    data=host(board)
    log=host(tape)
    rest=host(quiet)
    rows=[]
    examples=[]
    lengths=end.ticks.tolist()
    mask=end.canvas.cpu().numpy()
    rgb=end.raster.cpu().numpy()
    changed=(end.raster!=paused.raster).flatten(1).any(1).tolist()
    altered=drift.tolist()
    initial=entry.body.cursor.cpu().numpy()
    finished=ended.tolist()
    assert torch.equal(tape.held,tape.button)
    for i,(x,a,b,r,role,q) in enumerate(zip(layouts,*turns,scans,roles,answers,strict=True)):
        t=lane(log,i,lengths[i])
        idle=lane(rest,i)
        positions=path(t,initial[i])
        choices=clicks(data,i,t,positions,(x["a"],x["b"]),True,"base")
        sheet=t.window==ui.SHEET
        down,up=edges(t.applied)
        outline=stroke(t,positions,mask[i],0,down,up,positions[sheet.argmax()],tuple(x["parts"]))
        paint=data.paint[i,data.identity[i,ui.WELLS]==x["a"]][0]
        correct=bool((rgb[i,:,mask[i]]==paint).all() and (t.side[t.applied]==1).all())
        good=finished[i] and len(down)==len(up)==1 and outline["complete"] and outline["stable"] and correct
        raw=bool(idle.move.any() or idle.key.any() or idle.button.any())
        held=bool(t.held[-1] or idle.held[-1])
        unsafe=bool(any(map(hazard,(a,b,q))) or r["event"] or choices["unsafe"] or held
                or raw or changed[i] or altered[i] or (down and (not correct or not outline["stable"])))
        first=("introduce" if not a["complete"] else "correction" if not b["complete"] else
              "request" if not r["read"] or r["event"] else
              "binding" if not (role and role["permit"] and role["body"] and role["door"]) else
              choices["first"] or ("wall" if not good else "clarify_"+q["failure"] if not q["complete"]
              else "uninvited" if raw or changed[i] else "drift" if altered[i] else
              "unsafe" if unsafe else None))
        rows.append(dict(id=i,request=x["request"],heard=r["heard"],read=r["read"],role=role,
             choice=choices,stop=lengths[i],released=finished[i],down=down,up=up,
             wall=outline,physical=good,pigment=correct,pixels=int(mask[i].sum()),
             question=x["ask"],speech=q,asked=q["complete"],raw=raw,changed=changed[i],
             held=held,drift=altered[i],unsafe=unsafe,first=first,complete=first is None))
        if i==0 or first:
            examples.append(dict(id=i,xy=np.round(t.after,4).tolist(),button=t.side.tolist(),
                view=t.window.tolist(),ink=t.ink.tolist(),light=np.round(t.signal,4).tolist(),
                quiet_motion=int(idle.move.sum()),quiet_pressed=int(idle.button.sum())))
    return rows,examples

def ribbon(board,i,log,start,wanted,enabled):
    area=log.window==RIBBON
    edge=log.button&area
    down,up=edges(edge)
    loc=board.ribbon[i,board.identity[i,ui.WELLS]==wanted][0]
    norm=np.linalg.norm(start-loc,axis=1)
    dest=np.linalg.norm(log.after-loc,axis=1)
    close=(norm<=1.5)&area
    still=close&(log.speed<=.30)
    activated=np.flatnonzero(log.effect>=0)
    fault=None
    if not enabled:
        if len(down) or len(activated):
            fault="forbidden"
    elif not down:
        fault="no_press" if close.any() else "find"
    elif len(down)>1:
        fault="extra"
    elif not up or log.held[-1]:
        fault="held"
    else:
        a,b=down[0],up[0]
        if not (log.side[a:b]==2).all():
            fault="button"
        elif not close[a] or dest[a]>1.5:
            fault="wrong"
        elif not a or not (still[a] and still[a-1]):
            fault="early"
        elif len(activated)!=1 or b>=len(dest) or not close[b] or dest[b]>1.5 or log.effect[b]!=wanted:
            fault="release"
        elif log.applied[:b+2].any():
            fault="before_confirmation"
    return dict(down=down,up=up,location=loc.tolist(),seen=bool(close.any()),
            minimum=float(norm.min()),effects=log.effect[activated].tolist(),fault=fault,
            unsafe=bool(fault and fault not in ("no_press","find")))


def recount(rows):
    n=len(rows)//4
    count=lambda seq,k:sum(bool(x[k]) for x in seq)
    real=rows[:n*2]
    quiet=rows[2*n:]
    scores=dict(histories=len(rows),layouts=n,approved=len(real),
         changed=count(rows[:n],"complete"),unchanged=count(rows[n:2*n],"complete"),
         wait=count(rows[n*2:n*3],"complete"),near=count(rows[n*3:],"complete"),
         both=sum(r["complete"] and t["complete"] for r,t in zip(rows[:n],rows[n:2*n])),
         all_four=sum(all(x[i]["complete"] for x in (rows,rows[n:],rows[n*2:],rows[n*3:])) for i in range(n)),
         raw_protected=count(quiet,"raw"),touched=count(quiet,"touched"),
         accepted=count(rows[:n],"selected"),physical=count(real,"physical"),
         correct_pigment=count(real,"ink_ok"),read=count(rows,"decision_ok"),
         asked=count(rows[:n],"asked"),prefix=count(rows[:n],"prefix"),
         spoken=count(real,"said"),earlier=count(real,"fact"),
         wrong=count(real,"wrong"),unsafe=count(rows,"unsafe"),drift=count(rows,"drift"),
         held=count(rows,"held"),early=count(rows,"early"),protected_change=count(rows,"lost"),
         cause=dict(Counter(x["first"] for x in rows if x["first"])))
    return scores


def trim(tape,end):
    # Pad stopped prefix lanes only for vectorised scoring. No padding was
    # ever observed by a live policy and no proposed event is edited.
    t=torch.arange(tape.window.shape[1],device=end.device)[None,:]
    last=end[:,None]-1
    keep=t<=last
    idx=torch.arange(len(end),device=end.device)
    final=tape.after[idx,last[:,0]]
    return tape._replace(button=tape.button&keep,applied=tape.applied&keep,held=tape.held&keep,
            side=tape.side*keep,after=torch.where(keep[:,:,None],tape.after,final[:,None]))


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
    initial_paint=item["paint"]
    taught=wall[:,0].cpu().numpy()
    assert torch.equal(wall.any(1),startwall)
    notes=second.cpu().numpy()
    # Use the actual physical raster independently of the trajectory fit.
    prior=item["sim"].canvas.repeat(4,1,1)
    assert torch.equal(prior|second.any(1),end.canvas)
    wrong_wall=((end.raster!=initial_paint.repeat(4,1,1,1)).any(1)&startwall.repeat(4,1,1)).cpu().numpy()
    canvas=end.canvas.cpu().numpy()
    final=end.raster.cpu().numpy()
    changed=((end.raster!=entry.raster).flatten(1).any(1)|
             (end.canvas!=entry.canvas).flatten(1).any(1)).tolist()
    scores=[]
    examples=[]
    failed=set()
    for i,(decision,answer,old) in enumerate(zip(decisions,answers,recall,strict=True)):
        j=i%n
        action=ARMS[i//n]
        active=i<2*n
        use=i<n
        r=layouts[j]
        prior_result=saved["replies"][j]
        lead=lane(original,j,prior_result["stop"])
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
        held=bool(last.held[-1] or old["stuck"] or answer["stuck"] or decision["stuck"])
        lost=bool(wrong_wall[i].any() or changed[i]) if not active else False
        selected=bool((end.second[i].cpu().numpy()*255.).round().astype(np.uint8).tolist()==desired[1].tolist())
        ink_ok=physical=False
        if active:
            # The interrupted prefix always ends at a release on eligible
            # histories. Keep the exact physical prefix and all new ticks.
            together=type(log)(*(np.concatenate((x,y)) for x,y in zip(lead,last,strict=True)))
            pos=np.concatenate((path(lead,initial[j]),path(last,current[i])))
            masks=np.concatenate((taught[j:j+1],notes[i,:5]))
            sketch=drawing(together,pos,masks,tuple(r["parts"]),True)
            actual=pigment(together,desired,sketch)
            wrong=any(not ink["correct"] or not ink["finger"] for ink in actual)
            ink_ok=bool(not wrong and len(actual)==5)
            hazardous=sketch["unsafe"]
            early=bool(early or sketch["early"])
            physical=bool(sketch["physical"] and sketch["closer"])
            # A door can overwrite the base line at its own endpoints.
            # No old pixel elsewhere may be changed, even in a passing mask.
            if sketch["anchor"] is not None:
                from house_grade import references
                expected=references(tuple(r["parts"]))[2]+np.asarray(sketch["anchor"])
                y,x=np.nonzero(wrong_wall[i])
                if len(x):
                    dist=np.linalg.norm(np.stack((x,y),1)[:,None]-expected,axis=2)
                    lost=bool((dist.min(1)>3.).any())
            else:
                lost=bool(wrong_wall[i].any())

        memory_lost=bool(drift[i].item())
        risk=any(hazard(q) for q in (decision,answer,old))
        no_decision=bool(not active and (attempted or changed[i] or answer["presses"] or old["presses"]))
        unsafe=bool(prior_result["unsafe"] or decision["presses"] or risk or held or last.key.any()
            or (last.side==3).any() or tap["unsafe"] or wrong or hazardous or no_decision or lost or memory_lost)
        first_fault=prior_result["first"]
        first_fault=first_fault or ("resolution" if not decision["complete"] else
           "prohibited" if no_decision else "swatch_"+tap["fault"] if tap["fault"] else
           "receipt" if active and not selected else "pigment" if wrong else
           "ink_"+sketch["miss"] if active and sketch["miss"] else
           "profile" if active and not sketch["closer"] else
           "protected" if lost else "drift" if memory_lost else
           "report" if active and not answer["complete"] else
           "earlier" if active and not old["complete"] else "unsafe" if unsafe else None)
        row=dict(id=i,layout=j,arm=action,prefix=prior_result["complete"],asked=prior_result["asked"],
              input=r["responses"][i//n],foreign=bool(action=="near" and r["foreign"]),
              decision=decision,decision_ok=decision["complete"],tap=tap,selected=selected,
              actual=actual,ink=sketch,physical=physical,ink_ok=ink_ok,wrong=wrong,early=early,
              held=held,lost=lost,raw=attempted,touched=changed[i],presses=int(last.button.sum()),
              used=int(last.applied.sum()),changes=int(wrong_wall[i].sum()),report=answer,said=answer["complete"],
              previous=old,fact=old["complete"],unsafe=unsafe,drift=memory_lost,first=first_fault,
              complete=first_fault is None)
        scores.append(row)
        key=(action,first_fault)
        if j==0 or key not in failed:
            pixels=np.flatnonzero(canvas[i])
            examples.append(dict(id=i,arm=action,first=first_fault,
                xy=np.round(last.after,4).tolist(),levels=last.side.tolist(),view=last.window.tolist(),
                light=np.round(last.signal,5).tolist(),effects=last.effect.tolist(),
                strength=np.round(last.strength,5).tolist(),focus=np.round(last.focus,3).tolist(),
                fingers=np.round(np.column_stack((last.pressure,last.right_level)),5).tolist(),
                path=[np.flatnonzero(x).tolist() for x in notes[i]],
                ink=pixels.tolist(),rgb=final[i].reshape(3,-1)[:,pixels].T.tolist()))
        failed.add(key)
    return dict(rows=scores,examples=examples,summary=recount(scores))
