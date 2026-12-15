"""CPD. Reconstruct the influence of an earlier source on selected reading times."""
from pathlib import Path
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cascade_model import Cascade
from chain_switch_test import panel,metadata,NAMES,STEPS,TAG,BANK,initial,make
from cascade_test import symbols,endpoint,clock,save_json,WORK
from lessons import HERE,load_json


def transient(net,state,p,sensor):
    v,m = state
    if isinstance(net,Cascade):
        keep,gain,share,fixed,variable = p
        signal = (gain*v).tanh().unsqueeze(2)
        dst = sensor*share+torch.bmm(fixed+variable*m,signal).squeeze(2)
    else:
        # Plastic GRU. Compute its transient from the same candidate
        # as the network. No inference using the answer or the history index.
        wx,wh,gain = p
        i,j,k = F.linear(sensor,wx,net.offset).chunk(3,1)
        r,z,h = F.linear(v,wh).chunk(3,1)
        incoming = torch.bmm(m,(3.*v).tanh().unsqueeze(2)).squeeze(2)
        dst = (k+(i+r).sigmoid()*(h+net.inside+gain*incoming)).tanh()
    return (4.*(dst-v)).tanh()


def contribution(net,v,m,p):
    # Trace component alone before mixing with fixed input or GRU reset.
    if isinstance(net,Cascade):
        return torch.bmm(p[4]*m,(p[1]*v).tanh().unsqueeze(2)).squeeze(2)
    return p[2]*torch.bmm(m,(3.*v).tanh().unsqueeze(2)).squeeze(2)


def partition(net,p,hist,d,reverse):
    state = net.zero(hist[0])
    live = state[1] is not None
    increments = []
    for e in hist:
        if live:
            u = transient(net,state,p,e)
            increments.append(.42*u.unsqueeze(2)*u.unsqueeze(1))
        state = net.step(state,e,p)
    v,m = state
    if not live:
        return state,[None]*d
    assert len(increments)==d*4
    # Work backwards. A write is attenuated by later events only.
    # Every component remains indexed by destination AND source.
    groups = [torch.zeros_like(m) for _ in range(d)]
    retained = torch.ones_like(m)
    for i in range(len(increments)-1,-1,-1):
        term = increments[i]
        which = d-1-i//4 if reverse else i//4
        groups[which].addcmul_(retained,term)
        retained = retained*(.995*(1.-term.abs()))
    assert (sum(x.abs() for x in groups)<=1.00001).all()
    return state,groups


def answer(net,p,state,tail,source=None):
    v,m = state
    for t,e in enumerate(tail):
        if source is not None:
            m = source[t//3]
        v,m = net.step((v,m),e,p)
    score = net.read((v,m),p)
    assert torch.isfinite(score).all()
    return score.argmax(1)


def block(net,p,drive,d,reverse):
    state,groups = partition(net,p,drive[:4*d],d,reverse)
    v,m = state
    tail = drive[4*d:]
    assert len(tail)==3*d
    usual = answer(net,p,state,tail)
    fixed = answer(net,p,state,tail,[m]*d)
    info = dict(ordinary=usual,clamp=fixed)
    errors = drive.new_zeros((d*3+1,))
    rms = torch.zeros(d*3,d,dtype=torch.float64,device=v.device)
    if m is not None:
        recreated = sum(groups)
        errors[0] = (recreated-m).abs().max()
        current = v
        for j,sensor in enumerate(tail):
            actual = contribution(net,current,m,p)
            pieces = [contribution(net,current,g,p) for g in groups]
            errors[j+1] = (sum(pieces)-actual).abs().max()
            rms[j] = torch.stack(pieces).double().square().sum((1,2))
            current,_ = net.step((current,m),sensor,p)
        assert errors.max()<.0001
        info["rebuilt"] = answer(net,p,state,tail,[recreated]*d)
        assert torch.equal(info["rebuilt"],fixed)
        info["none"] = answer(net,p,state,tail,[torch.zeros_like(m)]*d)
    else:
        assert torch.equal(usual,fixed)
        info.update(rebuilt=fixed,none=fixed)
    for j in range(d):
        # Omission does not modify the ordinary state or the other
        # retained terms. Restore the entire original m after a short cut.
        missing = None if m is None else sum(g for k,g in enumerate(groups) if k!=j)
        info[f"all-{j+1}"] = answer(net,p,state,tail,[missing]*d)
        for q in range(d):
            selected = [m]*d
            selected[q] = missing
            info[f"{q+1}-{j+1}"] = answer(net,p,state,tail,selected)
    if m is None:
        assert all(torch.equal(usual,x) for x in info.values())
    return info,errors,rms


@torch.inference_mode()
def observe(net,t,d,o,device,small=False):
    raw,errors,current = [],[],[]
    p = net.physical()
    size = 32 if small else 384
    for j in range(0,size if small else len(t.y),size):
        x = torch.from_numpy(t.x[:7*d,j:j+size]).to(device)
        info,err,rms = block(net,p,net.drive(x),d,o=="r")
        raw.append(info)
        errors.append(err)
        current.append(rms)
    n = len(raw)*size
    assert small or n==len(t.y)
    signals = (sum(current)/(n*net.width)).sqrt()
    answers = {k:symbols(torch.cat([r[k] for r in raw]).cpu()) for k in raw[0]}
    return dict(**metadata(t),error=torch.stack(errors).amax(0).cpu().tolist(),
                rms=signals.cpu().tolist(),answer=answers)


def check(device):
    for a in "CFGP":
        net = initial(a,1).to(device).eval()
        for d,o in BANK:
            z = observe(net,panel(1,d,o),d,o,device,True)
            assert max(z["error"])<.0001
            if a in "CP":
                assert np.asarray(z["rms"]).max()>0.
            assert len(z["answer"])==4+d*(d+1)
        print(a,device,"reconstruction and selective temporary cut checked")


def run(n,device):
    net,m = endpoint(n,device,TAG,make,STEPS)
    partner = load_json(HERE/"results"/"CPX"/f"CPX_{n}_result.json")
    assert partner["meta"]==m
    panels = {}
    for d,o in BANK:
        k = str(d)+o
        t = panel(int(n[1]),d,o)
        r = panels[k] = observe(net,t,d,o,device)
        ref = partner["panels"][k]["answers"]
        assert ref["live-usual"]==r["answer"]["ordinary"]
        assert ref.get("clamp-usual",ref["live-usual"])==r["answer"]["clamp"]
    save_json(WORK/f"CPD_{n}_result.json",dict(meta=m,panels=panels),compact=True)
    print(clock(),"CPD",n,"reconstructed",flush=True)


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
