"""CPJ. The input can contain several new addresses at the same tick."""
from pathlib import Path
import argparse
import hashlib
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from chain_pulse_fit import story,keys,initial,make,WAIT,NAMES,TAG,STEPS,HALF
from chain_pulse_test import verify_trial
from cascade_data import ORDERS
from cascade_test import symbols,feedhash,endpoint,save_json,clock,WORK

SALT,N = 381311,192
CONFIG = dict(S=(1,3,False),D=(2,3,False),R=(2,3,True),T=(2,4,False),U=(2,4,True))
RATIOS = (.40,.65,.80)
MIX = {"A":(1,0,0),"B":(0,1,0),"C":(0,0,1),"AB":(1,1,0)}
for level,w in zip("lph",RATIOS):
    MIX.update({level+"AC":(w,0,1),level+"BC":(0,w,1),level+"ABC":(w,w,1)})
LABELS = tuple(MIX)
WEIGHTS = np.asarray(list(MIX.values()),np.float64)


def directions(rng,depth,width):
    found = []
    size = 0
    while size<N:
        sample = keys(rng,2048,depth,width,held=True)
        src = sample[:,0]
        dot = src @ src.transpose(0,2,1)
        keep = (np.abs(dot-np.eye(width))<.00001).all((1,2))
        found.append(sample[keep])
        size += keep.sum()
    return np.concatenate(found)[:N]


def panel(seed,k):
    d,width,rev = CONFIG[k]
    rng = np.random.default_rng([SALT,seed,d,width])
    raw = directions(rng,d,width)
    layers = rng.random((N,d,width)).argsort(-1)
    colours = ORDERS[rng.permutation(np.arange(N)%6)]
    table = np.array([[0,0,1,2],[2,0,1,0],[0,2,1,0]])[:,:width]
    values = colours[:,table].reshape(-1,width)
    n = N*3
    nodes = np.repeat(raw,3,axis=0)
    order = np.repeat(layers,3,axis=0)
    base = story(nodes,values,order,rev,np.zeros(n,np.int64),np.zeros(n,bool))
    row = np.zeros((len(MIX),n,base.x.shape[-1]),np.float32)
    a = WEIGHTS/np.linalg.norm(WEIGHTS,axis=1,keepdims=True)
    row[:,:,:HALF] = np.einsum("ka,nav->knv",a,nodes[:,0,:3]).astype(np.float32)
    assert np.array_equal(base.x[base.start],row[0])
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,base)
    h.update(row.tobytes())
    return base,row,dict(inputs=h.hexdigest(),order=symbols(colours.ravel())),values


def validate(seed,k):
    base,signal,_,values = panel(seed,k)
    d,width,rev = CONFIG[k]
    verify_trial(base,True,d,width)
    n = len(base.y)
    np.testing.assert_allclose((signal**2).sum(2),1.,atol=.000001)
    pure = signal[:3].transpose(1,0,2)
    products = np.einsum("kni,nai->nka",signal,pure)
    expected = WEIGHTS/np.linalg.norm(WEIGHTS,axis=1,keepdims=True)
    np.testing.assert_allclose(products,np.broadcast_to(expected,products.shape),atol=.000001)
    assert np.array_equal(signal[:,::3],signal[:,1::3]) and np.array_equal(signal[:,::3],signal[:,2::3])
    events = base.x[:base.start:2].transpose(1,0,2)
    if width==4:
        assert np.array_equal(np.sort(values[::3]),np.sort(values[1::3]))
        assert np.array_equal(np.sort(values[::3]),np.sort(values[2::3]))
    for a in range(3):
        current = pure[:,a,:HALF]
        for hop in range(d):
            same = (np.sign(events[:,:,:HALF])==np.sign(current[:,None])).all(-1)
            assert (same.sum(1)==1).all()
            e = events[np.arange(n),same.argmax(1)]
            current = e[:,HALF:2*HALF]
        assert np.array_equal(e[:,2*HALF:].argmax(1),values[:,a])
    if rev:
        first = panel(seed,"D" if width==3 else "T")[0]
        left = first.x[:base.start:2].reshape(d,width,n,-1)
        assert np.array_equal(left,base.x[:base.start:2].reshape(d,width,n,-1)[::-1])


@torch.inference_mode()
def observe(net,seed,k,device):
    base,signal,meta,_ = panel(seed,k)
    x = torch.from_numpy(base.x).to(device)
    p = net.physical()
    state = net.zero(x[0])
    for e in net.drive(x[:base.start]):
        state = net.step(state,e,p)
    before = [w.clone() for w in state if w is not None]
    scores = []
    for cue in net.drive(torch.from_numpy(signal).to(device)):
        pending = net.step(state,cue,p)
        for _ in range(WAIT):
            pending = net.step(pending,torch.zeros_like(cue),p)
        scores.append(net.read(pending,p))
    assert all(torch.equal(w,state[j]) for j,w in enumerate(before))
    out = torch.stack(scores)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(net(x),out[0],rtol=.0006,atol=.00015)
    choices = out.argmax(-1).cpu()
    return dict(**meta,pure=out[:3].cpu().tolist(),
                answers={k:symbols(q) for k,q in zip(LABELS,choices,strict=True)})


def check(device):
    for seed in (1,2,3):
        for k in CONFIG:
            validate(seed,k)
    for a in "CFGP":
        net = initial(a,1).eval().to(device)
        for k in CONFIG:
            r = observe(net,1,k,device)
            assert len(r["answers"])==13
    print("Perpendicular inputs, identical colour counts, every path and state replay checked",device)


def run(n,device):
    net,m = endpoint(n,device,TAG,make,STEPS)
    panels = {k:observe(net,int(n[1]),k,device) for k in CONFIG}
    save_json(WORK/f"CPJ_{n}_result.json",dict(meta=m,panels=panels),compact=True)
    print(clock(),"CPJ",n,"recorded",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+",choices=("check",*NAMES))
    ap.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    opt = ap.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if opt.names==["check"]:
        check(opt.device)
    else:
        for n in opt.names:
            run(n,opt.device)
