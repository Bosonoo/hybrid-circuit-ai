"""TINKER 52M writer. Run pre and fit in separate isolated processes.

All optimised streams begin with an explicit history start. State between
256-token segments goes through the single Writer recurrent transition.
"""
from pathlib import Path
import gc,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import briar_core as k
from briar_core import torch, w, N
import tinker_deck as d
from tinker_deck import c
import calicor_train as m
from calicor_train import t,p
from study_volumes import split
from study_writes import install

CUT=100
PINS={
    "fixed":(
        "fa0a8818390ff54251d38d94db486875fbbf418f366a2d5bfa2f0513c1dde79f",
        "87b3fc91ef0596f8abea852410b740c848941bd6fd5a1cceda86a046977a248f",
        "b921201c8cf98ea045b535c5ed8ddad9a0011f9ea30138e0be24b35549cd9475"),
    "varied":(
        "6ce914e3d09748512f9ea9740922858cb4f896ab9dee6109f40e461c5090ad45",
        "5c409776263002775f6e6fc5009ea4df394f39a2b6c0574d1d512e0c92dbb275",
        "0a81b87a732cd2abc75ba035df24776ce2c754e6ff6fa5c75bb64c6f9d123e4a")
}


def target(out,i,arm):
    assert arm in c.ARMS and i in (1,2,3)
    assert not any((v/".git").exists() for v in (out,*out.parents))
    return out/f"v2tinker{i}"/arm


def plan(i,arm,deck):
    assert deck["seed"]==i and arm in c.ARMS and d.b.seal(deck)==PINS[arm][i-1]
    keys=("briar_core","tinker_train","study_volumes","study_writes","seafold_trial",
          "worldschool_train","worldschool_clock","quickstep","calicor_train","calico_train",
          "blueleaf_quick","blueleaf_train","quickclass")
    return dict(seed=i, arm=arm, start=w.PARENTS[i-1], count=w.AMOUNT, faster=w.CHANGE,
                state=28197, deck=deck, receipt=PINS[arm][i-1], model=w.stamp(w.code()),
                programs={v:w.digest(Path(__file__).with_name(v+".py")) for v in keys},
                steps=N, first=CUT, groups=4, width=c.WIDTH, chunk=k.CHUNK,
                horizon=c.WIDTH, action=1,
                shares=[.5,.25,.25], optimizer="Adam", clip=1., schedule="cosine50",
                rate=k.RATE, lower=k.PART, end=k.fade(N), bits="bf16", runtime=str(torch.__version__))


def fit(origin,out,i,arm,phase):
    assert phase in ("check","pre","fit")
    root=split(origin,out)
    therm=m.a.Thermal()
    therm.sample(root)
    begin=time.monotonic()
    folder=target(out,i,arm)
    folder.mkdir(parents=True,exist_ok=True)
    deck,x,y,e=d.build(origin,i,arm)
    meta=plan(i,arm,deck)
    doc=folder/(phase+".json")
    if doc.is_file():
        older=w.read(doc)
        assert older["spec"]==meta
        return
    net,part,_=t.base(root,i)
    net.requires_grad_(True).train()
    assert w.flat(net)==meta["start"]
    p.fast.enable()
    opt=k.opt(net,part)
    x,y,e=(torch.from_numpy(u).to("cuda",dtype=torch.long) for u in (x,y,e))
    torch.cuda.reset_peak_memory_stats()
    assert sum(v.numel()for g in net.initial(4)for v in g)==4*meta["state"]
    rows,times=[],[]
    if phase=="fit" or (phase=="pre"and(folder/"step100.json").is_file()):
        state,rows,times=t.restore(folder,CUT,meta,net,opt)
        assert all(x[CUT,:,0]==0) and k.tape(state)
    start=len(rows)
    if phase=="fit":
        pre=w.read(folder/"pre.json")
        assert pre["spec"]==meta and rows==pre["history"][:CUT]
    audit=k.temporal_check(net,x[start],y[start],e[start])
    assert torch.cuda.max_memory_allocated()<=k.LIMIT
    therm.sample(root)
    print("TINKER",i,arm,phase,"verified paired forward and derivatives",audit["whole"]["request"],flush=True)
    timer=time.monotonic()
    engine=k.Graph(net,opt,x[start],y[start],e[start],"whole")
    assert torch.cuda.max_memory_allocated()<=k.LIMIT
    cold=time.monotonic()-timer
    print("capture",engine.eligible,round(cold,2),torch.cuda.max_memory_allocated(),flush=True)
    assert engine.eligible==w.AMOUNT
    if phase=="check":
        # No parameter changes in the compatibility probe.
        assert w.flat(net)==meta["start"] and not opt.state
        t.note(doc,dict(spec=meta,earlier=audit,control=engine.control,cold=cold,
                       peak=torch.cuda.max_memory_allocated()))
        return
    stop=110 if phase=="pre"else N
    for j in range(start+1,stop+1):
        if j%25==1:therm.sample(root)
        timer=time.monotonic()
        record,tail=engine.tick(j,x[j-1],y[j-1],e[j-1])
        if phase=="fit" and j<=110:
            assert record==pre["history"][j-1]
        assert torch.cuda.max_memory_allocated()<=k.LIMIT
        torch.cuda.synchronize()
        rows.append(record)
        times.append(time.monotonic()-timer)
        if j==CUT:
            t.capture(folder,j,meta,net,opt,tail,rows,times)
        if j%128==0 or j in (1,100,110,stop):
            print("TINKER",i,arm,j,round(record["loss"],5),therm.top,
                  round(sum(times),1),round(time.monotonic()-begin,1),flush=True)
    assert len(rows)==len(times)==stop
    if phase=="fit":
        assert start==CUT and rows[:110]==pre["history"] and rows[-1]["lr"]==k.fade(N)
        final=m.flat_file(folder,net)
    else:
        final=w.flat(net)
    changes=m.changes(root,i,net,part)
    therm.sample(root)
    result=dict(spec=meta,earlier=audit,control=engine.control,cold=cold,peak=torch.cuda.max_memory_allocated(),
                end=stop,start=start,restored=10 if phase=="fit" else 0,maximum=therm.top,
                pause=therm.pause,elapsed=time.monotonic()-begin,history=rows,durations=times,
                combined=final,changes=changes)
    print(t.note(doc,result),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    origin,out=map(Path,sys.argv[1:3])
    assert origin.resolve()==origin.absolute() and out.resolve()==out.absolute()
    install(t,out)
    for value in sys.argv[4:]:
        a,b=value.split("/")
        fit(origin,out,int(a),b,sys.argv[3])
        gc.collect()
        torch.cuda.empty_cache()
