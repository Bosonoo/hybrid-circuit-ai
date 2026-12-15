"""CPB. One identical current removal for the two questions in each world."""
from pathlib import Path
import argparse
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from trace_parts_test import transient,contribution,answer,initial,make,STEPS,TAG,NAMES,BANK
from chain_switch_test import panel,metadata,reconstruct
from chain_time_test import codes,HALF
from cascade_test import endpoint,symbols,save_json,clock,WORK
from lessons import HERE,load_json


def route(t,d,o):
    # Only used to score the two outcomes AFTER both interventions.
    # Follow the input identifiers. No destination colours used.
    events = t.x[:4*d:2].transpose(1,0,2).reshape(-1,d,2,t.x.shape[-1])
    if o=="r":
        events = events[:,::-1]
    key = codes(t.x[4*d,:,:HALF])
    rows = np.arange(len(key))
    marks = []
    for j in range(d):
        equal = codes(events[:,j,:,:HALF])==key[:,None]
        assert (equal.sum(1)==1).all()
        index = equal.argmax(1)
        assert (index[::2]!=index[1::2]).all()
        marks.append(symbols(index))
        if j+1<d:
            key = codes(events[rows,j,index,HALF:2*HALF])
    return marks


def split(net,p,hist,d,reverse):
    assert len(hist)==4*d and torch.equal(hist[:,::2],hist[:,1::2])
    state = net.zero(hist[0])
    terms = []
    for e in hist:
        if state[1] is not None:
            u = transient(net,state,p,e)
            terms.append(.42*u.unsqueeze(2)*u.unsqueeze(1))
        state = net.step(state,e,p)
    v,m = state
    assert torch.equal(v[::2],v[1::2])
    if m is None:
        return state,[None]*(d*2)
    assert torch.equal(m[::2],m[1::2])
    fade = torch.ones_like(m)
    groups = [torch.zeros_like(m) for _ in range(d*2)]
    for i in range(len(terms)-1,-1,-1):
        layer = d-1-i//4 if reverse else i//4
        item = 2*layer+(i//2)%2
        groups[item].addcmul_(fade,terms[i])
        fade = fade*(.995*(1.-terms[i].abs()))
    assert all(torch.equal(t[::2],t[1::2]) for t in groups)
    return state,groups


def query(net,p,drive,d,reverse):
    state,parts = split(net,p,drive[:4*d],d,reverse)
    v,m = state
    tail = drive[4*d:]
    assert len(tail)==d*3
    out = dict(ordinary=answer(net,p,state,tail),clamp=answer(net,p,state,tail,[m]*d))
    error = v.new_zeros((1+len(tail),))
    sizes = torch.zeros((len(v),d,2),dtype=torch.float64,device=v.device)
    if m is not None:
        recreated = sum(parts)
        error[0] = (recreated-m).abs().max()
        out["rebuilt"] = answer(net,p,state,tail,[recreated]*d)
        assert torch.equal(out["clamp"],out["rebuilt"])
        for j,e in enumerate(tail):
            current = contribution(net,v,m,p)
            separate = [contribution(net,v,g,p) for g in parts]
            error[j+1] = (sum(separate)-current).abs().max()
            for b in (0,1):
                sizes[:,j//3,b] += separate[(j//3)*2+b].double().square().sum(1)
            v,_ = net.step((v,m),e,p)
        assert torch.isfinite(sizes).all() and error.max()<.0001
    else:
        out["rebuilt"] = out["clamp"]
    for i,component in enumerate(parts):
        wires = [m]*d
        if component is not None:
            wires[i//2] = m-component
            assert torch.equal(wires[i//2][::2],wires[i//2][1::2])
        out[f"{i//2+1}-{i%2}"] = answer(net,p,state,tail,wires)
    if m is None:
        assert all(torch.equal(x,out["ordinary"]) for x in out.values())
    # Winner 0 = first statement at this level, 1 = second, 2 = tie.
    a,b = sizes.unbind(2)
    winner = (b>a).long()+2*(b==a).long()
    return out,error,winner


@torch.inference_mode()
def observe(net,t,d,o,device,small=False):
    p = net.physical()
    sets,errors,winners = [],[],[]
    size = 32 if small else 384
    for j in range(0,size if small else len(t.y),size):
        x = torch.from_numpy(t.x[:7*d,j:j+size]).to(device)
        obs,err,win = query(net,p,net.drive(x),d,o=="r")
        sets.append(obs)
        errors.append(err)
        winners.append(win)
    answers = {k:symbols(torch.cat([u[k] for u in sets]).cpu()) for k in sets[0]}
    stronger = [symbols(x) for x in torch.cat(winners).cpu().T]
    chosen = route(t,d,o)
    n = len(answers["ordinary"])
    assert small or n==len(t.y)
    return dict(**metadata(t),route=[s[:n] for s in chosen],win=stronger,answer=answers,
                error=torch.stack(errors).amax(0).cpu().tolist())


def check(device):
    for d,o in BANK:
        t = panel(1,d,o)
        reconstruct(t,d,d)
        for a in "CFGP":
            result = observe(initial(a,1).to(device).eval(),t,d,o,device,True)
            assert len(result["answer"])==2*d+3
            assert all(len(s)==32 for s in result["win"])
            assert all(set(s)=={"0","1"} for s in result["route"])
            assert all((set(s)=={"2"})==(a in "FG") for s in result["win"])
        print(device,d,o,"current reconstruction, both physical cuts and routes checked")


def run(n,device):
    net,meta = endpoint(n,device,TAG,make,STEPS)
    ref = load_json(HERE/"results"/"CPD"/f"CPD_{n}_result.json")
    assert ref["meta"]==meta
    panels = {}
    for d,o in BANK:
        t = panel(int(n[1]),d,o)
        reconstruct(t,d,d)
        k = str(d)+o
        z = panels[k] = observe(net,t,d,o,device)
        prev = ref["panels"][k]
        for field in ("inputs","gold"):
            assert prev[field]==z[field]
        for field in ("ordinary","clamp","rebuilt"):
            assert prev["answer"][field]==z["answer"][field]
    save_json(WORK/f"CPB_{n}_result.json",dict(meta=meta,panels=panels),compact=True)
    print(clock(),"CPB",n,"verified against CPD",flush=True)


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
