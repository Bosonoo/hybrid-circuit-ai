"""Private CPU return check with reproducible initialisation of the *unused* arm.

The original control is exempt from fitting. Recreate the initial voltage
path in the same floating-point operation order as the training machine.
Never apply this to a trained treatment. Require the original full hash,
the signed parent and the initial trainable tensor hash independently.
"""
import gc
import math
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foreshadow_restore import unseal,paths,train,examiner,w,unique,raw,restore


@torch.no_grad()
def original(model,i,source,proof,dest):
    assert model.arm=="forecast" and proof["arm"]=="original"
    assert w.flat(model.writer)==source["weights"]==w.PARENTS[i-1]
    assert not torch.count_nonzero(model.intent.returning.weight)
    before=w.flat(model)
    difference=0
    metadata=w.read(dest/"author_persist"/"fit.json")["method"]
    if proof["net"]!=before:
        # Produce uniform float32 samples, centre at zero BEFORE scaling.
        # Performing the product before the subtraction can round differently.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(train.SALT+i)
            for key,t in model.intent.named_parameters():
                if t.dim()==2:fan=t.size(1)
                else:assert t.dim()==1 and key.endswith(".bias")
                u=torch.rand(t.shape,dtype=torch.float32).numpy()
                x=(2.*u-1.)*np.float32(1./math.sqrt(fan))
                if key=="take.bias":x[128:]=-2.5
                if key=="observe.bias":x[128:]=-2.
                if key=="returning.weight":x.fill(0.)
                difference+=int(np.count_nonzero(t.numpy()!=x))
                t.copy_(torch.from_numpy(x))
    assert w.flat(model.writer)==source["weights"] and not torch.count_nonzero(model.intent.returning.weight)
    assert w.flat(model.enabled())==metadata["original"]
    assert w.flat(model)==proof["net"]
    return dict(native=before,changed=difference,initial=metadata["original"],parent=metadata["parent"])


@torch.no_grad()
def baseline(root,i,arm):
    parent,teach,src,dest=paths(root,i)
    assert arm in examiner.STATES
    info,_=train.source(parent,teach,"cpu")
    model=examiner.policy(parent,dest,info,"cpu",arm)
    p=dest/("author_"+arm)
    proof=w.read(p/"exam.json")["proof"]
    assert proof==w.read(p/"replay.json")["proof"]
    startup=original(model,i,info,proof,dest)
    assert proof["net"]==w.flat(model)
    # A small independent machine check. Floating trajectories need not match
    # across different kernels. Record each mismatch, never replace the GPU exam.
    clock=examiner.Clock(model,"cpu")
    book=w.read(parent/"queries.json")
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    sample=w.read(p/"far_0_0.json")
    data=w.read(teach/"branches.json")["far"][0]
    _,saved=clock.advance(data["context"][:12])
    straight,_=examiner.answer(clock,mask,data["job"][:12],saved)
    again,_=examiner.answer(clock,mask,data["job"][:12],saved.clone())
    assert straight==again
    def clean(seq):return [v for v in seq if v>=0]
    q=[int(clean(a)==clean(b)) for a,b in zip(straight["ids"],sample["job"]["ids"],strict=True)]
    witness=dict(seed=i,arm=arm,identity=w.flat(model),checked=w.digest(p/"exam.json"),
                 sample=w.stamp(straight),ticks=clock.ticks,equal=q,n=len(q),**startup)
    unique(p/"loaded.json",raw(witness))
    print("restored",i,arm,sum(q),"/",len(q),flush=True)


def verify(root,i,k):
    assert sys.flags.isolated and not sys.flags.optimize
    completed=unseal(root,i,k)
    for arm in completed:
        if arm=="original":baseline(root,i,arm)
        else:restore(root,i,arm)
        gc.collect()


if __name__=="__main__":
    verify(Path(sys.argv[1]).resolve(),int(sys.argv[2]),int(sys.argv[3]))
