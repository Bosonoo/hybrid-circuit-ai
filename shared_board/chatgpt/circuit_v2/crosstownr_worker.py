"""CROSSTOWNR. Reproduce an unchanged ending. Record one exponentially averaged writer.
Run under the original sealed trial in a new process. Never write into the origin.
"""
from pathlib import Path
import time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosstown_fit as f
from crosstown_fit import w,torch,k,put
START=24000
ALPHA=1.-2.**(-1./8.)
MILE=25
VER=32000


def run(home,seed,arm):
    assert arm in ("open","fresh") and seed in (1,2,3)
    begin=time.monotonic()
    safety=f.Safety(home)
    data=home/f"v2seafoldcourse{seed}"
    orig=home/f"v2crosstown{seed}"/arm
    new=home/f"v2crosstownr{seed}"/arm
    new.mkdir(parents=True,exist_ok=False)
    control=w.read(orig/"fit.json")
    cfg=control["config"]
    assert cfg["trainer"]==w.digest(Path(f.__file__))
    assert control["end"]==k.END==VER and k.PERIOD==MILE
    training=f.prepare(home,home,seed,arm)
    assert cfg["protocol"]==f.recipe(training)
    training.compile()
    history,tape,_=f.resume(training,orig,cfg,START)
    assert tape==control["tape"]and history==control["curve"][:START//MILE+1]
    assert len(tape)==10
    mark=w.flat(training.net)
    assert mark==w.read(orig/f"step{START}.json")["full"]
    # Exponential moving average for observation only. The learner is untouched.
    model=training.net
    shadow=k.create(data,seed,arm)
    shadow.load_state_dict(model.state_dict())
    shadow.requires_grad_(False)
    assert w.flat(shadow)==mark and w.flat(model)==mark
    assert all(v.data_ptr()!=q.data_ptr()for v,q in zip(shadow.parameters(),model.parameters(),strict=True))
    keep=[]
    torch.cuda.synchronize()
    born=time.monotonic()
    for j in range(START+1,VER+1):
        if j%500==1:safety.sample()
        row=f.numeric(training)
        assert len(row)==3
        if j%MILE==0:
            sample=training.measure(j)
            true=control["curve"][j//MILE]
            assert all(true[u]==v for u,v in sample.items()),j
            with torch.no_grad():
                for q,z in zip(shadow.parameters(),model.parameters(),strict=True):
                    q.lerp_(z,ALPHA)
                try:
                    training.net=shadow
                    value=training.measure(j)
                finally:training.net=model
            # Floor and peak are from the original optimiser trajectory.
            keep.append({**true,**value})
            if j%1000==0:print('averaged',j,round(time.monotonic()-begin,2),flush=True)
    torch.cuda.synchronize()
    assert len(keep)==320 and w.flat(model)==control["whole"]
    final=w.flat(shadow)
    assert final!=control["whole"]
    curve=history+keep
    assert [z["step"]for z in curve]==list(range(0,32001,MILE))
    safety.sample()
    writer=new/"writer.f32"
    w.dump_flat(writer,shadow)
    assert w.digest(writer)==final and writer.stat().st_size==4*w.AMOUNT
    receipt=dict(seed=seed,arm=arm,setup=born-begin,elapsed=time.monotonic()-begin,
                 steps=VER-START,matches=len(keep),alpha=ALPHA,initial=mark,whole=final,
                 unchanged=control["whole"],source=w.digest(orig/"fit.json"),version=w.digest(Path(__file__)),
                 tape=w.stamp(tape),actual=w.stamp(control["curve"]),averaged=keep,
                 curve=w.stamp(curve),peak=torch.cuda.max_memory_allocated(),heat=safety.top)
    record=new/"ending.json"
    code=put(record,receipt)
    print('restored',code,record.stat().st_size,final,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(__file__).resolve().parent.parent,int(sys.argv[1]),sys.argv[2])
