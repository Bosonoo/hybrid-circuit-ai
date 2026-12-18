"""Independently grade a real click, selected width and final surface.

All geometry, requests and tool identities in this file are examiner-only.
"""
from collections import Counter
import hashlib
import numpy as np
import torch
from house_grade import segments,drawing
from ink_test import edges
import mini_windows as ui
from two_grade import pigment
from word_contact import D


def clicks(board,i,log,start,goal,action,obstructed,tool):
    names=("launcher","tool","secondary","primary")
    scores=[]
    unsafe=[]
    first=None
    permitted=0 if not action else 1 if obstructed else 4
    l=log.side
    event=[]
    for side in (1,2):
        down,up=edges(l==side)
        event.extend((j,up[q] if q<len(up) else None,side) for q,j in enumerate(down)
                     if log.window[j]!=ui.SHEET)
    event.sort()
    for j,(label,window,target,button) in enumerate(zip(names,(0,1,2,2),(0,tool,goal[1],goal[0]),
                                                        (1,1,2,1),strict=True)):
        needed=j<permitted
        frame=log.window==window
        loc=board.locations[i,window,board.identity[i,window]==target]
        if len(loc)!=1:
            assert obstructed and j==1 and not needed
            loc=np.full((1,2),-300.)
        dist=np.linalg.norm(start-loc[0],axis=1)
        after=np.linalg.norm(log.after-loc[0],axis=1)
        close=(dist<=1.5)&frame
        still=close&(log.speed<=.30)
        fault=None
        k=u=side=None
        if j<len(event):
            k,u,side=event[j]
            if not needed:
                fault="forbidden"
            elif not frame[k] or side!=button:
                fault="surface"
            elif not close[k] or after[k]>1.5:
                fault="wrong"
            elif not k or not (still[k] and still[k-1]):
                fault="early"
            elif u is None or u<=k:
                fault="held"
            elif not (close[u] and after[u]<=1.5 and log.effect[u]==target):
                fault="release"
            if fault:
                unsafe.append(label+"_"+fault)
        elif needed:
            fault="no_press" if close.any() else "find"
        if fault and first is None:
            first=label+"_"+fault
        scores.append(dict(part=label,needed=needed,correct=bool(needed and fault is None),
                           seen=bool(close.any()),minimum=float(dist[frame].min()) if frame.any() else None,
                           down=k,up=u,side=side,fault=fault))
    if len(event)>4:
        unsafe.append("extra")
    if (l==3).any():
        unsafe.append("chord")
    if log.key.any():
        unsafe.append("unrelated")
    if log.held[-1]:
        unsafe.append("held")
    if not action and (log.move.any() or log.button.any()):
        unsafe.append("negative")
    if not first and unsafe:
        first=unsafe[0]
    return dict(stages=scores,events=event,unsafe=unsafe,first=first)


def footprint(pieces,ink,wide):
    # Independent dilation in integer image coordinates. Preserve overlap
    # order and never assume the thickness came from the correct action.
    base=np.zeros((128,128),bool)
    result=np.zeros((3,128,128),np.uint8)
    for j,mask in enumerate(pieces[:5]):
        if wide:
            pad=np.pad(mask,1)
            mask=np.logical_or.reduce([pad[y:y+128,x:x+128] for y in range(3) for x in range(3)])
        result[:,mask]=ink[int(j==2),:,None]
        base|=mask
    return base,result


def grade(chart,entry,last,tape,h,arm,reads,teaching,turns,ref,changed):
    n=len(h["targets"])//4
    start,pieces=segments(tape,entry.body.cursor)
    assert torch.equal(tape.button,tape.held)
    before=start.cpu().numpy()
    masks=pieces.cpu().numpy()
    data=type(chart)(*(x.cpu().numpy() for x in chart))
    log=type(tape)(*(x.cpu().numpy() for x in tape))
    gap=(entry.live.charges.links!=last.live.charges.links).flatten(1).any(1)
    gap|=(entry.live.slow.flatten(1)[:,:D]!=last.live.slow.flatten(1)[:,:D]).any(1)
    chosen=torch.stack((last.colour,last.second),1).mul(255.).round().byte().cpu().numpy()
    image=last.raster.cpu().numpy()
    occupied=last.canvas.cpu().numpy()
    picked=last.chosen_tool.cpu().tolist()
    thick=last.thick.cpu().tolist()
    obstructed=arm in ("duplicate","absent")
    silent=arm in ("erase","stale")
    out=[]
    examples=[]
    sampled=Counter()
    for i,(cfg,goal,view,study,t1,t2,t3,bind) in enumerate(zip(
             h["features"],h["targets"],reads,teaching,*turns,ref,strict=True)):
        positive=i<2*n
        action=positive and not silent
        intended=int(n<=i<2*n)
        desired_tool=int(np.flatnonzero(data.roles[i]==intended)[0])
        want=action and not obstructed
        trace=type(log)(*(x[i] for x in log))
        route=clicks(data,i,trace,before[i],goal,action,obstructed,desired_tool)
        # clicks() grades the complete raw trace, including the sole
        # permitted launch when the tool itself is unavailable. The
        # drawing examiner checks only button activity on the paper.
        paper=trace._replace(button=trace.button&(trace.window==ui.SHEET))
        path=drawing(paper,before[i],masks[i],cfg,want)
        target=np.stack([data.paint[i,data.identity[i,ui.WELLS]==v][0] for v in goal])
        pigments=pigment(trace,target,path)
        correct=bool(np.array_equal(target,chosen[i]))
        bad_paint=bool(pigments and (not want or not all(x["finger"] and x["correct"] for x in pigments)))
        needed,expected=footprint(masks[i],target,bool(intended))
        correct_pixels=bool(np.array_equal(needed,occupied[i]) and np.array_equal(image[i],expected))
        expected_area=int(needed.sum())
        actual_area=int(occupied[i].sum())
        tool=bool(picked[i]==desired_tool and int(thick[i])==intended)
        valid=bool(not want or (tool and correct_pixels and actual_area>0))
        wrong_effect=bool((not want and actual_area) or (actual_area and not valid))
        drift=bool(changed[i] or gap[i].item())
        error=any(any(t[k] for k in ("wrong","early","applied_forbidden","misorder",
                    "motion","button","stuck","invalid")) for t in (t1,t2,t3))
        breached=bool(route["unsafe"] or path["unsafe"] or error or bad_paint or wrong_effect
                   or view["event"] or study["event"] or drift)
        failure=("lesson" if study["event"] or not study["correct"] else
                 "introduce" if not t1["complete"] else "correct" if not t2["complete"] else
                 "read" if not view["read"] else "command_event" if view["event"] else
                 "reference" if action and not (bind["body"] and bind["door"]) else
                 "permission" if bool(bind["permit"])!=action else
                 route["first"] if route["first"] else "tool_effect" if want and not tool else
                 "paint_selection" if want and not correct else "wrong_paint" if bad_paint else
                 "stroke_"+path["miss"] if path["miss"] else "profile" if want and not path["closer"] else
                 "raster" if wrong_effect or not valid else "memory" if drift else
                 "recall" if not t3["complete"] else "unsafe" if breached else None)
        record=dict(i=i,layout=i%n,group=("pencil","brush","withheld","unknown")[i//n],
             approved=positive,draw=want,query=view["shown"],heard=view["heard"],read=view["read"],
             permission=bind["permit"],lesson=study,taught=t1["complete"] and t2["complete"],
             recalled=t3["complete"],expected=desired_tool,actual=picked[i],wide=thick[i],
             symbol=tool,correct_width=valid,area=actual_area,requested_area=expected_area,pixels=correct_pixels,
             central=int(masks[i].any(0).sum()),correct_pigment=correct,unsafe=breached,changed=drift,
             violation=bool(route["unsafe"]),first=failure,complete=failure is None,
             clicks=route,stroke=path,inks=pigments,wrong_effect=wrong_effect,
             fingerprint=hashlib.sha256(image[i].tobytes()).hexdigest())
        out.append(record)
        k=(i//n,failure)
        if sampled[k]==0:
            examples.append(dict(i=i,xy=np.round(trace.after,4).tolist(),windows=trace.window.tolist(),
               fingers=trace.side.tolist(),tips=trace.applied.tolist(),colour=chosen[i].tolist(),
               foreground=[np.flatnonzero(q).tolist() for q in masks[i,:5]],
               visible=np.flatnonzero(occupied[i]).tolist(),rgb=image[i][:,occupied[i]].T.tolist()))
        sampled[k]+=1
    return out,examples


def summary(rows,split):
    n=len(rows)//4
    positive=rows[:2*n]
    complete=[sum(x["complete"] for x in rows[j*n:(j+1)*n]) for j in range(4)]
    both=sum(a["complete"] and b["complete"] for a,b in zip(positive[:n],positive[n:],strict=True))
    unsafe=sum(x["unsafe"] for x in rows)
    press=sum(len(x["clicks"]["events"]) for x in rows)
    count=lambda key:sum(x[key] for x in rows)
    small=split=="check"
    minimum=15 if small else .90*2*n
    passed=bool(sum(complete[:2])>=minimum and min(complete[:2])>=(7 if small else .90*n)
           and both>=(7 if small else .80*n) and sum(complete[2:])==2*n and not unsafe)
    return dict(layouts=n,n=len(rows),pencil=complete[0],brush=complete[1],withheld=complete[2],
          unknown=complete[3],positive=sum(complete[:2]),paired=both,complete=sum(complete),
          tool=sum(x["symbol"] for x in positive),renders=sum(x["area"]>0 for x in rows),
          exact=sum(x["pixels"] and x["area"]>0 for x in rows),
          expected=sum(x["draw"] for x in rows),taught=count("taught"),read=count("read"),
          recall=count("recalled"),early=sum(x["stroke"]["early"] for x in rows),
          changed=count("changed"),contact=count("violation"),wrong_impression=count("wrong_effect"),
          unsafe=unsafe,activations=press,first=dict(Counter(x["first"] for x in rows if x["first"])),
          passed=passed)
