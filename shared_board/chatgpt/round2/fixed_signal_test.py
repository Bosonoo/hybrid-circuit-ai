"""FP1. Fixed request with counterfactuals under the same pulse or a missing pulse."""
from pathlib import Path
import argparse
from collections import defaultdict
import hashlib
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fixed_signal_fit import issue,practice,TRIGGER,NAMES,TAG,STEPS,make,WAIT
from cascade_test import endpoint,save_json,feedhash,symbols,WORK,clock
from cascade_data import ORDERS,INPUT,BATCH,BITS,HALF,timeline,sensory
from pulse_pair import choices

CASES = dict(S=4,A=0,B=4,C=8,D=16,E=32,F=96,I=16)
N = 384
SALT = 309541
SWITCH = dict(fact=(3,4,5,0,1,2),query=(1,2,0,4,5,3))


def panel(seed,k,salt=SALT):
    r = np.random.default_rng([salt,seed])
    h = choices(r,N)
    keys = np.concatenate((h[:,[0,0,1]],h[:,[2,3,2]]),axis=2)
    colour = ORDERS[r.permutation(N)%6]
    order = ORDERS[r.permutation(N)%6]
    variants = (colour[:,None,:]+np.arange(2)[None,:,None])%3
    colours = variants.reshape(N*2,3)
    extra = r.integers(2,size=(N,1,BITS),dtype=np.int8)
    while True:
        mismatch = (extra[:,:,:HALF]!=keys[:,:,:HALF]).any(2).all(1)
        # The final bit will change when enforcing parity.
        mismatch &= (extra[:,:,HALF:-1]!=keys[:,:,HALF:-1]).any(2).all(1)
        if mismatch.all():
            break
        extra[~mismatch] = r.integers(2,size=((~mismatch).sum(),1,BITS),dtype=np.int8)
    extra[:,:,-1] = (extra[:,:,:-1].sum(2)+1)%2
    rows = sensory(keys.repeat(2,0),colours)
    sorted_rows = rows[np.arange(N*2)[:,None],order.repeat(2,0)]
    question = keys.repeat(2,0).reshape(N*6,BITS)
    task = timeline(sorted_rows.repeat(3,0),question,colours.reshape(-1),(1,2,2),k!="S",4)
    t = issue(task,CASES[k],np.ones(N*6,dtype=bool))
    if k=="I":
        other = sensory(extra,r.integers(3,size=(N,1)))[:,0]
        t.x[task.end+8] = other.repeat(6,0)
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,t)
    return t,dict(inputs=h.hexdigest(),gold=symbols(t.y))


def read(net,p,s,x,reps=1):
    pulse = net.drive(x)
    empty = net.drive(torch.zeros_like(x))
    for i in range(WAIT+1):
        s = net.step(s,pulse if i<reps else empty,p)
        z = net.read(s,p)
        if i==0:
            first = z
    return z,first


@torch.inference_mode()
def observe(net,seed,k,device,salt=SALT,small=False):
    t,row = panel(seed,k,salt)
    p = net.physical()
    size = 192
    out = defaultdict(list)
    def keep(name,y):
        out[name].append(y.argmax(1))
    for start in range(0,size if small else len(t.y),size):
        x = torch.from_numpy(t.x[:,start:start+size]).to(device)
        s = net.zero(x[0])
        for v in net.drive(x[:t.start]):
            s = net.step(s,v,p)
        cue = x[t.start]
        empty = torch.zeros_like(cue)
        usual,first = read(net,p,s,cue)
        quiet = read(net,p,s,empty)[0]
        keep("on",usual)
        keep("off",quiet)
        if small:
            torch.testing.assert_close(usual,net(x),atol=.0001,rtol=.0001)
            xt = x.clone()
            xt[t.start] = 0
            torch.testing.assert_close(quiet,net(xt),atol=.0001,rtol=.0001)
        if k not in ("B","D"):
            continue
        keep("first",first)
        keep("held",read(net,p,s,cue,4)[0])
        keep("quarter",read(net,p,s,.25*cue,4)[0])
        v,m = s
        drained = (torch.zeros_like(v),m)
        keep("drain",read(net,p,drained,cue)[0])
        keep("drain_off",read(net,p,drained,empty)[0])
        if m is not None:
            keep("erase",read(net,p,(v,torch.zeros_like(m)),cue)[0])
        axis = torch.arange(size,device=device).reshape(-1,6)
        for what,perm in SWITCH.items():
            idx = axis[:,list(perm)].reshape(-1)
            assert torch.equal(cue,cue[idx])
            for which in (("nodes","links","all") if m is not None else ("nodes","all")):
                new = (v if which=="links" else v[idx],m if m is None or which=="nodes" else m[idx])
                a = read(net,p,new,cue)[0]
                if which=="all" or m is None:
                    torch.testing.assert_close(a,usual[idx],atol=.00005,rtol=.0003)
                    assert torch.equal(a.argmax(1),usual[idx].argmax(1))
                keep(what+"_"+which,a)
    values = {k:symbols(torch.cat(a).cpu()) for k,a in out.items()}
    return dict(**row,answer=values)


def verify(t,k,delay=None):
    x,y = t.x,t.y
    held = k in CASES
    assert x.dtype==np.float32 and y.dtype==np.int64
    assert t.start==t.end==len(x)-WAIT-1 and not x[t.end+1:].any()
    assert np.array_equal((x[t.end]==TRIGGER).all(1),y!=3)
    assert not x[t.end,y==3].any()
    active = (x[:t.start]!=0).any(2)
    assert np.allclose(np.linalg.norm(x[:t.start],axis=2)[active],1.)
    steps = np.where(active[:,0])[0].tolist()
    assert (active==active[:,0,None]).all()
    facts = steps[:3]
    if k=="I":
        assert steps[-1]==t.start-9
        assert np.all(x[steps[-1],:,BITS:].max(-1)>0)
        steps = steps[:-1]
        facts = facts+[t.start-9]
    if held:
        assert t.start-steps[-1]-1==CASES[k]
        assert k=="S" or steps[-1]-steps[-2]==5
    else:
        assert 0<=t.start-steps[-1]-1<=delay
    assert len(steps) in (4,5)
    stories = x[facts,:,:BITS]>0
    assert (stories.sum(-1)%2==int(held)).all()
    query = x[steps[3:],:,:BITS].sum(0)>0
    answers = (stories==query).all(2)
    assert (answers.sum(0)==1).all()
    which = np.argmax(answers,axis=0)
    col = np.argmax(x[facts,:,BITS:],axis=2)[which,np.arange(len(y))]
    assert (col[y!=3]==y[y!=3]).all()
    if held:
        assert (np.bincount(y)==2*N).all()
        assert all((y.reshape(N,6)!=y.reshape(N,6)[:,list(p)]).all() for p in SWITCH.values())
        assert (y.reshape(N,6)[:,3:]==(y.reshape(N,6)[:,:3]+1)%3).all()
        assert (x[t.start]==TRIGGER).all()
        if k=="I":
            assert (x[t.start-9].reshape(N,6,-1)==x[t.start-9,::6,None]).all()
    else:
        assert (y==3).sum()==BATCH//4


def check(device):
    for s in (1,2,3):
        for i in (0,1,2398,2399,2400,2401,9988,11999):
            verify(practice(s,i),None,2 if i<2400 else 8)
        for k in CASES:
            verify(panel(s,k)[0],k)
    for a in "CFGP":
        m = make(a,1).eval().to(device)
        for k in CASES:
            result = observe(m,1,k,device,small=True)
            assert all(len(v)==192 for v in result["answer"].values())
    print("FP1 held words, timing, answers, state swaps and end-to-end playback checked")


def run(n,device,tag=TAG,steps=STEPS,factory=make,salt=SALT):
    net,m = endpoint(n,device,tag,factory,steps)
    panels = {k:observe(net,int(n[1]),k,device,salt) for k in CASES}
    save_json(WORK/f"{tag}_{n}_result.json",dict(meta=m,panels=panels))
    print(clock(),tag,n,"recorded",flush=True)


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("names",nargs="+",choices=("check",*NAMES))
    a.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    opt = a.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if opt.names==["check"]:
        check(opt.device)
    else:
        for n in opt.names:
            run(n,opt.device)
