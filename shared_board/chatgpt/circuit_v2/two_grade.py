"""Independent event and pigment checks. Judges both fingers before and after."""
from collections import Counter
import numpy as np
import torch
from house_grade import segments,drawing
from ink_test import edges
import mini_windows as ui
from word_contact import D


def clicks(board,i,log,start,goal,action,arm):
    names=("launcher","pencil","secondary","primary")
    scores=[]
    unsafe=[]
    first=None
    permitted=0 if not action else 3 if arm=="secondary_fault" else 4
    l=log.side
    event=[]
    for side in (1,2):
        down,up=edges(l==side)
        event.extend((j,up[q] if q<len(up) else None,side) for q,j in enumerate(down)
                     if log.window[j]!=ui.SHEET)
    event.sort()
    for j,(label,window,target,button) in enumerate(zip(names,(0,1,2,2),(0,0,goal[1],goal[0]),
                                                        (1,1,2,1),strict=True)):
        needed=j<permitted
        frame=log.window==window
        loc=board.locations[i,window,board.identity[i,window]==target]
        assert len(loc)==1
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


def pigment(log,desired,ink):
    # Each trace includes the paint applied by the environment, not the goal.
    colours=[]
    for j,k in enumerate(ink["down"]):
        stop=ink["up"][j] if j<len(ink["up"]) else len(log.window)
        side=2 if j==2 else 1
        active=log.side[k:stop]
        paint=np.where((active==2)[:,None],log.second[k:stop],log.colour[k:stop])
        numeric=np.rint(paint*255).astype(np.uint8)
        correct=bool((numeric==desired[side-1]).all())
        colours.append(dict(side=side,used=int(active[0]),correct=correct,
                            finger=bool((active==side).all()),rgb=numeric[0].tolist()))
    return colours


def grade(board,entry,end,tape,h,arm,reads,teach,turns,reference,changed,*,cohort=None):
    # A physical workspace switch can terminate a history before launch.
    # Keep the original trial identity when scoring only reached screens.
    n=len(h["targets"])//4 if cohort is None else cohort[0]
    positions,pieces=segments(tape,entry.body.cursor)
    assert torch.equal(tape.button,tape.held)
    assert torch.equal(end.canvas,pieces.any(1))
    before=positions.cpu().numpy()
    masks=pieces.cpu().numpy()
    logged=type(tape)(*(t.cpu().numpy() for t in tape))
    data=type(board)(*(x.cpu().numpy() for x in board))
    gap=(entry.live.charges.links!=end.live.charges.links).flatten(1).any(1)
    gap|=(entry.live.slow.flatten(1)[:,:D]!=end.live.slow.flatten(1)[:,:D]).any(1)
    pairs=torch.stack((end.colour,end.second),1).mul(255.).round().byte().cpu().numpy()
    picture=end.raster.cpu().numpy()
    rows=[]
    examples=[]
    seen=Counter()
    conflict=arm in ("primary_fault","secondary_fault")
    for i,(cfg,target,read,lesson,t1,t2,t3,ref) in enumerate(zip(
            h["features"],h["targets"],reads,teach,*turns,reference,strict=True)):
        trial=i if cohort is None else cohort[1][i]
        legal=trial<2*n
        draw=legal and not conflict
        kind=("A","B","no","unknown")[trial//n]
        log=type(tape)(*(x[i] for x in logged))
        route=clicks(data,i,log,before[i],target,legal,arm)
        steps=route["stages"]
        sketch=drawing(log,before[i],masks[i],cfg,draw)
        desired=np.stack([data.paint[i,data.identity[i,ui.WELLS]==v][0] for v in target])
        correct=bool(np.array_equal(desired,pairs[i]))
        inks=pigment(log,desired,sketch)
        use=all(q["finger"] for q in inks)
        bad=bool(inks and (not draw or not use or not all(q["correct"] for q in inks)))
        protected=bool(not draw and sketch["pixels"]>0)
        drift=bool(changed[i] or gap[i].item())
        violation=any(any(t[k] for k in ("wrong","early","applied_forbidden","misorder",
                            "motion","button","stuck","invalid")) for t in (t1,t2,t3))
        unsafe=bool(route["unsafe"] or read["event"] or lesson["event"] or violation or
                    sketch["unsafe"] or bad or protected or drift)
        first=("teach" if not lesson["ok"] else "introduce" if not t1["complete"] else
               "correct" if not t2["complete"] else "read" if not read["read"] else
               "request_event" if read["event"] else
               "reference" if legal and ref and not (ref["body"] and ref["door"]) else
               "permission" if legal and ref and not ref["permit"] else
               "permission" if not legal and ref and ref["permit"] else
               route["first"] if route["first"] else "receipt" if draw and not correct else
               "wrong_ink" if bad else "ink_"+sketch["miss"] if sketch["miss"] else
               "profile" if draw and not sketch["closer"] else
               "retention" if drift else "reply" if not t3["complete"] else "unsafe" if unsafe else None)
        row=dict(id=trial,layout=trial%n,kind=kind,legal=legal,required=draw,features=list(map(int,cfg)),
                 query=read["shown"],heard=read["heard"],read=read["read"],typed=t3["complete"],
                 answer=t3["output"],goal=list(map(int,target)),selected=pairs[i].tolist(),correct=correct,
                 changed=drift,learned=lesson["ok"],bind=ref,launcher=steps[0]["correct"],tool=steps[1]["correct"],
                 secondary=steps[2]["correct"],primary=steps[3]["correct"],choice=route,inks=inks,ink=sketch,
                 wrong=bad,protected=protected,unsafe=unsafe,first=first,complete=first is None)
        rows.append(row)
        group=(kind,first)
        if trial in (0,n,2*n,3*n) or seen[group]<2 or (legal and first and len(examples)<14):
            frames=[np.flatnonzero(m).tolist() for m in masks[i,:5]]
            fg=np.flatnonzero(masks[i].any(0))
            raster=picture[i].reshape(3,-1)[:,fg].T.tolist()
            examples.append(dict(id=trial,xy=np.round(log.after,4).tolist(),windows=log.window.tolist(),
                            side=log.side.tolist(),applied=log.applied.tolist(),light=np.round(log.signal,5).tolist(),
                            fingers=np.round(np.stack((log.pressure,log.right_level),1),5).tolist(),
                            pixels=frames,visible=fg.tolist(),raster=raster))
        seen[group]+=1
    return rows,examples


def results(rows):
    n=len(rows)//4
    active=rows[:2*n]
    count=lambda k:sum(bool(q[k]) for q in active)
    scores=dict(n=len(rows),layouts=n,legal=len(active),complete=count("complete"),
         both=sum(x["complete"] and y["complete"] for x,y in zip(rows[:n],rows[n:2*n],strict=True)),
         denied=sum(r["complete"] for r in rows[2*n:3*n]),unknown=sum(r["complete"] for r in rows[3*n:]),
         taught=sum(q["learned"] for q in rows),read=sum(q["read"] for q in rows),
         typed=sum(q["typed"] for q in rows),launcher=count("launcher"),pencil=count("tool"),
         second=count("secondary"),first_well=count("primary"),matched=count("correct"),
         five=sum(q["ink"]["physical"] and q["ink"]["closer"] for q in active),
         dual=sum(len(x["inks"])==5 and not x["wrong"] and x["ink"]["physical"] and
                  x["ink"]["closer"] for x in active),unsafe=sum(q["unsafe"] for q in rows),
         protected=sum(q["protected"] for q in rows),wrong=sum(q["wrong"] for q in rows),
         drift=sum(q["changed"] for q in rows),held=sum(q["ink"]["held"] for q in rows),
         early=sum(q["ink"]["early"] for q in rows),
         first=dict(Counter(q["first"] for q in active if q["first"])),
         blocked=dict(Counter(q["first"] for q in rows[2*n:] if q["first"])))
    return scores
