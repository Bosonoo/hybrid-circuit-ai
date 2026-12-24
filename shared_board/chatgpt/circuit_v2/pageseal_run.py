"""PAGESEAL. Examiner-only changes to restored HOMEPORT simulations."""
from pathlib import Path
from time import monotonic
import os,sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import homeport_run as hp
from homeport_run import actor,lab,original,room,w,cases
from homeport_cell import older
WHEN=("story","pause","art")
EXTRA=("page","echo","both","other")


def root(h,i):return h/f"v2pageseal{i}"


def keys():
    return [(z,a)for z in WHEN for a in ("usual","say")+(EXTRA if z=="art"else())]


def scripts():
    return {**hp.scripts(),"pageseal_run":w.digest(Path(__file__))}


def load(arm,tag,entry,atlas,stage):
    src=arm/(tag+"_"+stage+".npz")
    assert entry["file"]==w.digest(src)
    with np.load(src,allow_pickle=False)as z: data=dict(z)
    assert original.stamp(data)==entry["state"]
    return lab.recover(data,atlas)


def tail(t):
    d=t.person.core.working.speech.detected
    y=d[:,older.SPLIT:]
    assert y.shape==(1,33)
    return y


def restore_tail(t,value):
    s=t.person
    c=s.core
    u=c.working
    raw=u.speech
    d=raw.detected.clone()
    assert d[:,older.SPLIT:].shape==value.shape
    d[:,older.SPLIT:]=value
    t=t._replace(person=s._replace(core=c._replace(working=u._replace(speech=raw._replace(detected=d)))))
    assert torch.equal(tail(t),value)
    return t


def prepare(arm,proof,atlas,form):
    chapter={}
    for k,plan in enumerate(cases.cases(form)):
        label=form+"_%02d"%k
        file=arm/(label+".json")
        assert w.digest(file)==proof["cases"][label]
        prior=w.read(file)
        assert prior["layout"]==w.stamp(plan)and prior["case"]==k and prior["form"]==form
        z=prior["save"].get("story")
        trace=tail(load(arm,label,z,atlas,"story")[0]).clone()if z else None
        chapter[k]=(plan,label,prior,trace)
    return chapter


def donor(chapter,k):
    u=chapter[k][-1]
    if u is not None:
        for shift in range(1,len(chapter)):
            alt=(k+shift)%len(chapter)
            v=chapter[alt][-1]
            if v is not None and not torch.equal(u,v):return alt
    return -1


def trial(net,atlas,face,arm,chapter,k,stage,action,reverse):
    plan,tag,base,story=chapter[k]
    if stage not in base["save"]:return None
    t,p=load(arm,tag,base["save"][stage],atlas,stage)
    cfg,question=hp.page(atlas,face,plan,3)
    assert question==cases.requests(base["form"],k,plan)[2]
    t,p=lab.between(net,t,p,atlas,cfg,question)
    trace=tail(t)
    earlier=base["visits"][2]
    book=earlier["sent"]
    assert story is not None and (not earlier["submitted"]or torch.equal(story[0],older.trace(book)))
    idx=p.books.index(book)if earlier["submitted"]and book and book in p.books else -1
    visible=int(idx>=0)
    alt=donor(chapter,k)
    if action in ("both","page","other")and idx>0:
        pages=p.books.copy()
        pages.insert(0,pages.pop(idx))
        p.show(pages)
    if action in ("echo","both"):t=restore_tail(t,story)
    if action=="other"and alt>=0:t=restore_tail(t,chapter[alt][-1])
    changed=int(not torch.equal(tail(t),trace))
    trace_id=w.stamp(tail(t).tolist())
    before=w.stamp(p.books)
    assert p.book==p.offset==0
    prior=[]
    def speech(module,values,output):
        x,y=output
        assert x.shape==(1,3)and not prior
        prior.append(int(x.argmax()))
        if action!="usual"and prior[0]!=1:
            out=torch.zeros_like(x)
            out[0,1]=1.
            return out,y
    hook=net.choice.register_forward_hook(speech)
    try:
        _,_,z=lab.runturn(net,t,p,atlas,reverse=reverse)
    finally:hook.remove()
    if action=="usual"and stage in ("story","art"):
        assert z==base["probes"]["name"if stage=="story"else"return"]
    if not prior:assert not z["accepted"]
    v=dict(zip(older.LABELS,z["visual"],strict=True))if z["visual"]else{}
    return dict(row=z,offer=int(v.get("offered",0)),saw=int(v.get("visible",0)),
        broad=int(v.get("range_ok",0)),same=int(v.get("trace_ok",0)),accept=int(v.get("accept",0)),
        match=int(visible and idx==0 or idx>0 and action in ("page","both","other")),
        donor=alt,found=visible,index=idx,raw=prior[0]if prior else -1,
        alter=changed,echo=trace_id,documents=before)


def case(net,atlas,face,arm,chapter,k,reverse):
    cache={}
    for stage,a in (reversed(keys())if reverse else keys()):
        key=stage+"_"+a
        # Do not assert that the saved action choice is correct.
        # The output hook only runs at the first decision in this trial.
        cache[key]=trial(net,atlas,face,arm,chapter,k,stage,a,reverse)
    for stage in WHEN:
        ordinary,oracle=[cache[stage+"_"+a]for a in ("usual","say")]
        if not ordinary:assert oracle is None
        else:
            assert ordinary["raw"]==oracle["raw"]
            if ordinary["raw"]==1:assert ordinary==oracle
    return dict(case=k,decks=cache)


def run(h,i,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    assert phase in ("check","exam","replay")and i in (1,2,3)
    t0=monotonic()
    room(h)
    out=root(h,i)
    if phase!="check":out.mkdir(exist_ok=True)
    arm=hp.site(h,i)/"off"
    v=w.read(arm/"exam.json")["proof"]
    assert v==w.read(arm/"replay.json")["proof"]and v["scripts"]==hp.scripts()
    net,_,receipt=hp.system.retrieve(h,i,"off")
    face=receipt["earlier"]["face"]
    atlas,seal=hp.desk.surface.atlas(h)
    assert v["atlas"]==seal and v["policy"]==receipt["policy"] and v["arm"]=="off"and v["seed"]==i
    proof=dict(seed=i,policy=v["policy"],scripts=scripts(),tests=w.digest(arm/"exam.json"),
               replay=w.digest(arm/"replay.json"),cases={},steps=0)
    again=phase=="replay"
    for form in (reversed(cases.PANELS)if again else cases.PANELS):
        chapter=prepare(arm,v,atlas,form)
        for k in (reversed(chapter)if again else chapter):
            if phase=="check"and k!=2:continue
            room(h)
            tag=chapter[k][1]
            row=case(net,atlas,face,arm,chapter,k,again)
            if phase=="check":
                assert row==case(net,atlas,face,arm,chapter,k,True)
                print("PAGESEAL identity",i,len(keys()),round(monotonic()-t0,1),flush=True)
                return
            proof["cases"][tag]=hp.signed(out,tag,row,again)
            proof["steps"]+=sum(r["row"]["elapsed"]for r in row["decks"].values()if r)
            print("PAGESEAL",i,phase,tag,proof["steps"],round(monotonic()-t0,1),flush=True)
    if again:assert proof==w.read(out/"exam.json")["proof"]
    p=out/(phase+".json")
    if p.exists():assert w.read(p)["proof"]==proof
    else:w.write(p,dict(proof=proof,seconds=monotonic()-t0))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
