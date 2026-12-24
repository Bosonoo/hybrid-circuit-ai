"""FRONTSTEP. Frozen, simulated first turn. No policy change is deployed."""
from pathlib import Path
import os, sys
from time import monotonic
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import homeport_run as hp
from homeport_run import actor,lab,room,w,cases,live,Desk

PROMPTS={"fresh":"Which worker can warn them? Answer with only the job.",
         "quiet":"This is background only. Give no reply and do not act."}
BRANCHES=("usual","say","fresh","ask","quiet")


def root(h,i):return h/f"v2frontstep{i}"


def scripts():
    return {**hp.scripts(),"frontstep_run":w.digest(Path(__file__))}


def message(plan,b):
    text,slot=plan["posts"][0]
    assert slot=="job"
    if b in ("usual","say"):return text
    q=plan["original"]["setup"]+" "+PROMPTS["fresh"if b=="ask"else b]
    assert len(q)<=256 and q!=text
    return q


def opening(net,pair,atlas,face,plan,b,reverse):
    t=actor.start(net,live.initial(net,pair))
    cfg,src=hp.page(atlas,face,plan,0)
    assert src==message(plan,"usual")
    q=message(plan,b)
    p=Desk(atlas,cfg,q)
    image=hp.original.stamp({"shown":p.frame()})
    observed=[]
    def pick(module,values,output):
        x,y=output
        assert not observed and x.shape==(1,3)
        raw=int(x.argmax())
        observed.append(dict(choice=raw,volts=x.softmax(-1)[0].tolist(),
                 text=w.stamp(values[0].tolist()),paper=w.stamp(values[1].tolist()),
                 second=w.stamp(y.tolist())))
        if b in ("say","ask")and raw!=1:
            z=torch.zeros_like(x)
            z[0,1]=1
            return z,y
    handle=net.choice.register_forward_hook(pick)
    try:
        _,_,row=lab.runturn(net,t,p,atlas,reverse=reverse)
    finally:handle.remove()
    assert row["target"]==w.stamp(q)
    assert len(observed)==int(row["accepted"])
    return dict(screen=image,read=observed,row=row)


def case(net,pair,atlas,face,plan,k,ref,again):
    tests={}
    for b in reversed(BRANCHES)if again else BRANCHES:
        tests[b]=opening(net,pair,atlas,face,plan,b,again)
    assert tests["usual"]["row"]==ref["visits"][0]
    for b,g in (("usual","say"),("fresh","ask")):
        a,z=tests[b],tests[g]
        assert a["screen"]==z["screen"]and a["read"]==z["read"]
        assert all(a["row"][j]==z["row"][j]for j in ("full","before","target","heard","visible"))
        if not a["read"]or a["read"][0]["choice"]==1:assert a==z
        else:assert z["row"]["mode"]==1
    return dict(j=k,layout=w.stamp(plan),cases=tests)


def run(h,i,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    assert phase in ("check","exam","replay")and i in (1,2,3)
    room(h)
    t0=monotonic()
    site=root(h,i)
    if phase!="check":site.mkdir(exist_ok=True)
    arm=hp.site(h,i)/"off"
    v=w.read(arm/"exam.json")["proof"]
    assert v==w.read(arm/"replay.json")["proof"]and v["scripts"]==hp.scripts()
    net,pair,receipt=hp.system.retrieve(h,i,"off")
    face=receipt["earlier"]["face"]
    atlas,seal=hp.desk.surface.atlas(h)
    assert v["atlas"]==seal and v["policy"]==receipt["policy"] and v["arm"]=="off"and v["seed"]==i
    proof=dict(seed=i,policy=v["policy"],scripts=scripts(),tests=w.digest(arm/"exam.json"),
               replay=w.digest(arm/"replay.json"),cases={},steps=0)
    again=phase=="replay"
    suite=[(form,k,p)for form in cases.PANELS for k,p in enumerate(cases.cases(form))]
    assert len(suite)==16
    for form,k,p in suite:
        assert len({message(p,b)for b in BRANCHES})==3
    for form,k,plan in reversed(suite)if again else suite:
        if phase=="check"and k!=2:continue
        room(h)
        label=form+"_%02d"%k
        origin=arm/(label+".json")
        assert w.digest(origin)==v["cases"][label]
        ref=w.read(origin)
        assert ref["layout"]==w.stamp(plan)
        r=case(net,pair,atlas,face,plan,k,ref,again)
        if phase=="check":
            assert r==case(net,pair,atlas,face,plan,k,ref,True)
            print("FRONTSTEP matched forks",i,form,len(BRANCHES),round(monotonic()-t0,1),flush=True)
            continue
        proof["cases"][label]=hp.signed(site,label,r,again)
        proof["steps"]+=sum(u["row"]["elapsed"]for u in r["cases"].values())
        print("FRONTSTEP",i,phase,label,proof["steps"],round(monotonic()-t0,1),flush=True)
    if phase=="check":return
    if again:assert proof==w.read(site/"exam.json")["proof"]
    p=site/(phase+".json")
    if p.exists():assert w.read(p)["proof"]==proof
    else:w.write(p,dict(proof=proof,seconds=monotonic()-t0))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
