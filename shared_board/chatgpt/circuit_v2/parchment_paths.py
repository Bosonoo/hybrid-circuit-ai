"""PARCHMENT. Render through the existing retinal path. Fork examiner and training copies only."""
import torch
from earmark_run import bits,outcome,policy
from ownvoice_run import roll,substitute,first,scene,same,grade,sig,visible,codes,proof,replay
from twins_cases import line
from parchment_cases import PHASES,OBJECTS,ENDS,SEED,stream
from parchment_cell import View,sense


def inspect(w,atlas,r,step,initial,raw,answer,rng):
    route,h=w.net.scan(raw,initial,False)
    reply=outcome(w,route,h,rng,answer)
    return sense(w.net,route,h),reply,h


def confidence_only(t):
    return [float(v) for v in t[0]]


def signal(q):
    return View(*(torch.tensor([q[k]],dtype=torch.float32) for k in View._fields))


def opening(w,atlas,r,i,j,panel):
    obs,meta=first(w,atlas,r,r["write"])
    assert meta["identical"]==1 and obs.first>=0
    h0=obs.page.language
    teacher=panel=="lesson"
    given=None
    if teacher:
        seed=SEED+101*j+i
        given=[*w.port.encode(codes(r["given"])),3]
        assert len(given)<=12
    else:
        seed=stream(panel,i,j)
    gen=torch.Generator().manual_seed(seed).get_state()
    h,rec,rng=roll(w,replay(h0),gen,given)
    words=rec["text"]
    mark=grade(r["hero"],words,rec["stopped"])
    if teacher:
        assert words==r["given"] and mark["exact"] and mark["item"]==r["choice"]
    ok=int(bool(mark["exact"] and (teacher or obs.first==0) and meta["observed"]))
    data=dict(**mark,**dict(source=sig(r),menu0=obs.light.tolist(),route0=obs.first,
         observed=meta["observed"],image=meta["image"],initial=meta["history"],accepted=ok,
         live=bits(h),draw=seed,position=proof(rng),pressure=proof(h[-1][-1].contiguous())))
    return data,words,h,h0[-1][-1],rng


def branches(w,atlas,r,i,j,panel,audit=None):
    """Every continuation starts with the same old stream. Only the examiner knows the goal."""
    info,words,h,prior,rng=opening(w,atlas,r,i,j,panel)
    def see(msg,stage="check",file=False):
        return visible(w.desk,atlas,scene(r,stage),msg,file)
    cases={"intact":h,"neutral":substitute(h,prior)}
    assert same(substitute(cases["neutral"],h[-1][-1]),h)
    controls={}
    for k in ("aside","change","quiet","read"):
        raw=see(r[k],"edit" if k in ("aside","change") else k)
        menu,second=w.net.scan(raw,h,False)
        if k in ("aside","change"):
            cases[k]=second
        z=sense(w.net,menu,second)
        controls[k]=dict(route=policy(menu),**{n:confidence_only(v) for n,v in z._asdict().items()})
        if k=="read":
            controls[k]["reply"]=outcome(w,menu,second,rng,r["hero"])
        if audit:
            audit(w,raw,h,False,menu,second,z)
    assert list(cases)==list(PHASES)
    prompt=see(r["check"])
    eligible=info["accepted"]
    item=info["item"]
    wanted=line(r,item) if item>=0 else ""
    # Pages are available to the writer only after the explicit page transition below.
    views=[]
    if eligible:
        views.append((words,wanted))
        if panel!="lesson":
            peer=(item+1)%len(OBJECTS)
            views.append((r["hero"]+" found the "+OBJECTS[peer]+".",line(r,peer)))
    rows=[]
    viewed={}
    for phase,state in cases.items():
        goal=r["changed"]+ENDS[r["second"]] if phase=="change" else wanted
        observed,pred,now=inspect(w,atlas,r,phase,state,prompt,goal,rng)
        row={k:confidence_only(v) for k,v in observed._asdict().items()}
        assert torch.equal(observed.menu,signal(row).menu)
        if audit:
            audit(w,prompt,state,False,observed.menu[0],now,observed)
        views_after=[]
        for index,(doc,expected) in enumerate(views):
            raw=see(doc,file=True)
            menu,nxt=w.net.scan(raw,now,True)
            if audit:
                audit(w,raw,now,True,menu,nxt,None)
            # After a changed plan, neither the obsolete page nor its swapped
            # version should overrule the new instruction.
            target=goal if phase=="change" or index==0 else expected
            key=sig([bits(nxt),menu.tolist(),target])
            if key not in viewed:
                viewed[key]=outcome(w,menu,nxt,rng,target)
            views_after.append(viewed[key])
        valid=int(bool(eligible and (phase not in controls or controls[phase]["route"]==2)))
        x=int(bool(pred["exact"]))
        y=int(bool(views_after and views_after[0]["exact"] and views_after[0]["route"]==0))
        z=int(bool(len(views_after)>1 and views_after[1]["exact"] and views_after[1]["route"]==0))
        rows.append(dict(phase=phase,eligible=valid,original=pred["route"],query=bits(state),
               **row,direct=pred,views=views_after,solo=x,paper=y,other=z))
    # The causal contrast changes only the earlier competing strengths.
    for k in ("menu","context","original","views"):
        assert rows[0][k]==rows[1][k],k
    assert same(substitute(cases["neutral"],h[-1][-1]),h)
    assert bits(h)==info["live"] and proof(rng)==info["position"]
    return dict(start=info,controls=controls,choices=rows)
