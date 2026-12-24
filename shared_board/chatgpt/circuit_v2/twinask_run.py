"""TWINASK. Hold the architecture and label opportunities fixed. No device."""
import sys,time,os
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinask_cases as c
import turnstiler_run as f
from turnstiler_run import code,stamp,w,live

ARMS=("ordered","gru")


def site(h,i):
    assert i in range(1,4)
    return h/f"v2twinask{i}"


def files():
    return {**f.methods(),**{k:w.digest(Path(__file__).with_name(k+".py"))
                 for k in ("twinask_cases","twinask_run")}}


def run(h,i,action):
    assert sys.flags.isolated and not sys.flags.optimize and h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert action in ("check","fit","repeat")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    reverse=action=="repeat"
    short=action=="check"
    path=site(h,i)
    f.room(h)
    start=time.monotonic()
    probe=c.panel()
    courses,ids,changes=c.make(i,probe)
    y=torch.tensor([r[1] for r in courses["original"]])
    assert ids.shape==(f.STEPS,f.BATCH) and f.RATE==.003
    parent=f.old.site(h,i)
    orig=w.read(parent/"fit.json")["proof"]
    assert orig==w.read(parent/"repeat.json")["proof"]
    assert orig["course"]==code(courses["original"]) and orig["files"]==f.old.files()
    assert stamp(y.numpy())==orig["label"]
    if not short:path.mkdir(exist_ok=True)
    xt=live.encode([v[3] for v in probe])
    proof=dict(seed=i,files=files(),parent=w.digest(parent/"fit.json"),torch=str(torch.__version__),
           items=code(probe),test=stamp(xt.numpy()),index=stamp(ids.numpy()),labels=stamp(y.numpy()),
           selected=code(changes),batch=f.BATCH,steps=f.STEPS,rate=f.RATE,courses={},runs={})
    times={}
    for m in (reversed(c.METHODS) if reverse else c.METHODS):
        source=courses[m]
        x=live.encode([v[0] for v in source])
        assert x.shape==(6144,10,512)
        # Count active word and adjacent contacts even with the many-to-one hash.
        freq=torch.bincount(ids.flatten(),minlength=6144)
        active=(x.any(-1).sum(-1)*freq).sum().item()
        totals=torch.zeros(512,dtype=torch.long)
        for at in range(0,len(x),128):
            b=x[at:at+128]
            totals+=(b.sum(1)*freq[at:at+len(b),None]).sum(0)
        proof["courses"][m]=dict(practice=code(source),image=stamp(x.numpy()),
             active=active,totals=stamp(totals.numpy()),
             unique=len(set(line for line,_ in source)),clauses=code(sorted(c.occur([source[j]for j in changes]).items())))
        if m=="original":assert orig["image"]==stamp(x.numpy())
        for a in (reversed(ARMS) if reverse else ARMS):
            begin=time.monotonic()
            tag=m+"_"+a
            model,initial,train=f.fit(i,a,x,y,ids,2 if short else f.STEPS)
            assert initial==orig["runs"][a]["before"]
            guess=f.judge(model,xt)
            assert len(guess["winners"])==len(probe)
            if short:continue
            raw=f.weights(model)
            finish=f.save(path/(tag+".f32"),raw,reverse)
            body=f.save(path/(tag+".json"),f.raw_json(dict(**guess,steps=train)),reverse)
            proof["runs"][tag]=dict(arm=a,method=m,n=model.n,start=initial,finish=finish,body=body,
                 total=f.STEPS*f.BATCH*(10*model.multiplies+3*model.width))
            times[tag]=time.monotonic()-begin
            print("TWINASK",i,tag,action,round(times[tag],1),flush=True)
        del x
    for k in ("totals","active","clauses"):
        assert proof["courses"]["joint"][k]==proof["courses"]["repeat"][k]
    if short:
        print("TWINASK fixture",i,len(probe),proof["items"],proof["courses"]["joint"]["active"])
        return
    if reverse:assert w.read(path/"fit.json")["proof"]==proof
    dest=path/(action+".json")
    if dest.exists():assert w.read(dest)["proof"]==proof
    else:w.write(dest,dict(proof=proof,seconds=time.monotonic()-start,times=times))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
