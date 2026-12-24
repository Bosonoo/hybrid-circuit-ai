"""SHIPMATE. Unforced first response, including silence, in the generated desktop only."""
from pathlib import Path
from time import monotonic
import sys,os
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import shipmate_port as port
import shipmate_turn as lab
from shipmate_port import earlier,actor,hp,room,site,w,original,live
from portvoice_cases import SLOTS,WANT,messages
from scrollback_world import Desk

OPEN=(0,6,7,8,14,13,15)
OLD={0:"usual",6:"fresh",7:"quiet"}


def scripts():
    return {**port.scripts(),**{q:w.digest(Path(__file__).with_name(q+".py"))
                 for q in ("shipmate_turn","shipmate_run")}}


def at_rest(net,pair,atlas,cfg,post,rev):
    t=actor.start(net,live.initial(net,pair))
    p=Desk(atlas,cfg,post)
    arr=lab.store(t,p)
    if rev:t,p=lab.recover(arr,atlas)
    return t,p


def fixture(net,pair,atlas,cfg,msg):
    t,p=at_rest(net,pair,atlas,cfg,msg,False)
    frame=p.frame().copy()
    pane=lab.panel(atlas,p)
    state=lab.store(t,p)
    def first(s,world):
        a,q,r,_=actor.tick(net,frame.copy(),s,pane)
        return (original.stamp(lab.store(q,world)),a.tolist(),lab.r.signal(r))
    a,u,r,_=actor.tick(net,frame,t,pane,age=1)
    assert r is None and not a.any() and u.person.core.understood==0
    v=first(t,p)
    p.wish="none"
    p.message="changed"
    p.button=(7,9)
    p.frame_at=(15,22,14)
    # Keep only the observation. Compare all numerical outputs without
    # comparing hidden simulator state to deliberately altered labels.
    out,changed,item,_=actor.tick(net,frame.copy(),t,pane)
    u,q=lab.recover(state,atlas)
    assert v==(original.stamp(lab.store(changed,q)),out.tolist(),lab.r.signal(item))
    assert v==first(u,q)


def case(h,i,arm,net,pair,atlas,face,form,j,plan,cues,ref,again,check):
    label=form+"_%02d"%j
    questions=messages(form,j,plan)
    hist=earlier.ref.root(h,i)/(label+".json")
    assert w.digest(hist)==ref["cases"][label]
    old=w.read(hist)
    tests={}
    for k in reversed(OPEN)if again else OPEN:
        cfg,_=hp.page(atlas,face,plan,SLOTS[k%8])
        msg=questions[k//8][k%8]
        if check:fixture(net,pair,atlas,cfg,msg)
        t,p=at_rest(net,pair,atlas,cfg,msg,again)
        expected=cues[label][str(k)]
        view=original.stamp({"shown":p.frame()})
        assert view==expected["frame"]and w.stamp(msg)==expected["input"]
        _,_,row=lab.runturn(net,t,p,atlas,reverse=again)
        assert row["target"]==w.stamp(msg)
        assert row["accepted"]==int(bool(expected["volts"]))
        if row["accepted"]:
            assert row["decision"]==expected["volts"][arm]
        else:assert not row["active"]
        eq=-1
        if k in OLD:
            baseline=old["cases"][OLD[k]]
            assert view==baseline["screen"] and row["before"]==baseline["row"]["before"]
            prev=baseline["row"]
            eq=int(all(row[x]==prev[x]for x in hp.MATCH))
            if arm=="reference":assert eq
        tests[str(k)]=dict(screen=view,eq=eq,row=row)
    return dict(cases=tests,prior=w.digest(hist),j=j,form=form,layout=w.stamp(plan))


@torch.no_grad()
def run(h,i,a,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    assert phase in ("check","exam","replay")
    t0=monotonic()
    room(h)
    net,pair,receipt=port.load(h,i,a)
    root=site(h,i)/a
    face=receipt["source"]["earlier"]["face"]
    aux=earlier.site(h,i)
    x=w.read(aux/"exam.json")["proof"]
    assert w.digest(aux/"replay.json")==receipt["portvoice"]and x==w.read(aux/"replay.json")["proof"]
    assert x["scripts"]==earlier.scripts()
    ref=earlier.ref.root(h,i)
    old=w.read(ref/"exam.json")["proof"]
    assert old==w.read(ref/"replay.json")["proof"]and old["scripts"]==earlier.ref.scripts()
    atlas,seal=hp.desk.surface.atlas(h)
    assert seal==x["atlas"]and x["policy"]==old["policy"]==receipt["source"]["policy"]
    proof=dict(seed=i,arm=a,port=w.digest(root/"port.json"),policy=receipt["policy"],atlas=seal,
               prior=w.digest(ref/"replay.json"),reader=receipt["reader"],scripts=scripts(),
               limits=[lab.LIMIT,lab.BROWSE,lab.INK,lab.SETTLE],cases={},steps=0)
    again=phase=="replay"
    check=phase=="check"
    suite=[(form,j,p)for form in hp.cases.PANELS for j,p in enumerate(hp.cases.cases(form))]
    for form,j,plan in reversed(suite)if again else suite:
        if check and j!=2:continue
        room(h)
        label=form+"_%02d"%j
        args=h,i,a,net,pair,atlas,face,form,j,plan,x["examples"],old
        d=case(*args,again,check)
        if check:
            assert d==case(*args,True,False)
            print("SHIPMATE check",i,a,form,len(OPEN),round(monotonic()-t0,1),flush=True)
            continue
        proof["cases"][label]=hp.signed(root,label,d,again)
        proof["steps"]+=sum(u["row"]["elapsed"]for u in d["cases"].values())
        print("SHIPMATE",i,a,phase,label,proof["steps"],round(monotonic()-t0,1),flush=True)
    if check:return
    if again:assert proof==w.read(root/"exam.json")["proof"]
    p=root/(phase+".json")
    if p.exists():assert w.read(p)["proof"]==proof
    else:w.write(p,dict(proof=proof,seconds=monotonic()-t0))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
