"""CA1. Private endpoint checks, paired interventions and local sensitivity."""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import WORK, save_json, load_json
from cascade_fit import clock, digest, feedhash, STEPS, ORDER
from cascade_model import make, Control
from cascade_data import challenge, PANELS, DECODE, PAIRS, INPUT

AFTER = (0, 1, 2, 3, 6, 12)
WINDOW = (1, 4, 12, 32)
BINS = 96


def endpoint(name, device, tag="CA1", factory=make, steps=STEPS):
    stem = tag+"_"+name
    data = torch.load(WORK/(stem+".pt"), weights_only=True, map_location="cpu")
    m = data["meta"]
    assert m == load_json(WORK/(stem+"_train.json"))
    assert m["updates"]==steps and m["name"]==name and m["tag"]==tag
    assert digest(data["model"])==m["model_hash"]
    net = factory(name[0],int(name[1]))
    from pulse_starts import uniform
    uniform(net,name,m)
    net.load_state_dict(data["model"])
    return net.eval().to(device),m


def gru_step(net, state, sensor, cut=None):
    # GRU candidate current. Keep the reset and update gates intact.
    # PyTorch multiplies the recurrent candidate, including its bias,
    # by reset. Six links out of 58 instead of eight out of 80.
    r = net.rnn
    v = state[0]
    u = F.linear(sensor,r.weight_ih_l0,r.bias_ih_l0)
    i,j,k = u.chunk(3,-1)
    a,b,c = F.linear(v,r.weight_hh_l0,r.bias_hh_l0).chunk(3,-1)
    reset = (i+a).sigmoid()
    keep = (j+b).sigmoid()
    w = r.weight_hh_l0.chunk(3,0)[2]
    bias = r.bias_hh_l0.chunk(3,0)[2]
    paths = reset[:,:,None] * w * v[:,None,:]
    if cut:
        scores = paths.abs() if cut=="strong" else torch.rand_like(paths)
        paths = paths.scatter(2,scores.topk(round(net.width*.10),dim=2).indices,0.)
    incoming = paths.sum(-1) + reset * bias
    return keep * v + (1.-keep)*(k+incoming).tanh(),None


def change(state, mode):
    v,m = state
    def swap(x):
        return x.reshape(-1,2,*x.shape[1:]).flip(1).flatten(0,1)
    if mode=="swap_link":
        return v,swap(m)
    if mode=="swap_node":
        return swap(v),m
    if mode=="clear_link":
        return v,torch.zeros_like(m)
    if mode=="clear_node":
        return torch.zeros_like(v),m
    if mode=="clear_all":
        return torch.zeros_like(v),None if m is None else torch.zeros_like(m)
    raise KeyError(mode)


def tail(net,p,initial,signals,cut=None):
    state = initial
    for e in signals:
        if cut and isinstance(net,Control):
            state = gru_step(net,state,e,cut)
        else:
            state = net.step(state,e,p,cut=cut)
    return net.read(state,p)


def perturb(net, params, state, blank):
    v,m = state
    delta = torch.zeros_like(v)
    delta[:, 0] = torch.where(v[:,0]>0, -1.e-4, 1.e-4)
    d = (v+delta,m)
    result = {}
    def norm(a):
        return torch.linalg.vector_norm(a.flatten(1),dim=-1)
    initial = norm(v-d[0])
    for step in range(1, max(WINDOW)+1):
        state = net.step(state,blank,params)
        d = net.step(d,blank,params)
        if step in WINDOW:
            turn = dict(voltage=norm(state[0]-d[0])/initial,
                        changed=(net.read(state,params).argmax(1)!=net.read(d,params).argmax(1)).float(),
                        amplitude=state[0].square().mean(1).sqrt())
            if m is not None:
                turn.update(memory=norm(state[1]-d[1])/initial,
                            trace_rms=state[1].square().mean((1,2)).sqrt())
            result[str(step)] = turn
    return result


def symbols(y):
    return "".join(str(j) for j in y.tolist())

@torch.no_grad()
def observe(net, seed, panel, trial, device):
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,trial)
    assert len(trial.y) % BINS == 0 and BINS % 2==0
    p = net.physical()
    results,drift = {},{}
    torch.manual_seed(227009+seed)
    for start in range(0,len(trial.y),BINS):
        x = torch.from_numpy(trial.x[:,start:start+BINS]).to(device)
        sensors = net.drive(x)
        s = net.zero(x[0])
        def record(k, logits):
            results.setdefault(k,[]).append(logits.argmax(1))
        for j,e in enumerate(sensors.unbind()):
            if j==trial.start:
                base = s
            if j==trial.end:
                pre = s
            s = net.step(s,e,p)
            if j==trial.end:
                final = s
            if j==trial.end+DECODE:
                ordinary = net.read(s,p)
                record("full", ordinary)
            if panel=="L" and j-trial.end in AFTER:
                record("t"+str(j-trial.end),net.read(s,p))
        if start==0:
            torch.testing.assert_close(net(x[:trial.end+1+DECODE]),ordinary,
                                       atol=.0004,rtol=.0004)
        if panel in ("S","L"):
            modes = ["clear_node","clear_all","swap_node"]
            if base[1] is not None:
                modes.extend(["swap_link","clear_link"])
            for mode in modes:
                record(mode,tail(net,p,change(base,mode),
                                 sensors[trial.start:trial.end+1+DECODE]))
        if panel=="L":
            post = sensors[trial.end:trial.end+1+DECODE]
            if start==0:
                if isinstance(net,Control):
                    check = pre
                    for f in post:
                        check = gru_step(net,check,f)
                else:
                    check = pre
                    for f in post:
                        check = net.step(check,f,p,record=[])
                torch.testing.assert_close(net.read(check,p),ordinary,atol=.0002,rtol=.0002)
            for cut in ("strong","random"):
                record(cut, tail(net,p,pre,post,cut))
            for t,r in perturb(net,p,final,sensors[-1]).items():
                for key,array in r.items():
                    drift.setdefault(t,{}).setdefault(key,[]).append(array)
    body = dict(inputs=h.hexdigest(),gold=symbols(trial.y),answer={})
    for key,items in results.items():
        body["answer"][key] = symbols(torch.cat(items).cpu())
    if drift:
        body["sensitivity"] = {}
        for t,all_metrics in drift.items():
            stats = {}
            for metric,tensors in all_metrics.items():
                v = torch.cat(tensors).cpu().double().numpy()
                stats[metric] = [float(a) for a in (np.median(v),np.quantile(v,.95),np.mean(v))]
            body["sensitivity"][t] = stats
    return body


def assess(name,device,tag="CA1",factory=make,steps=STEPS,get=challenge):
    net,meta = endpoint(name,device,tag,factory,steps)
    output = dict(meta=meta,measurements={})
    seed = int(name[1])
    print(clock(),name,"start")
    for panel in PANELS:
        trial = get(seed,panel)
        output["measurements"][panel] = observe(net,seed,panel,trial,device)
    save_json(WORK/f"{tag}_{name}_result.json",output)
    print(clock(),name,"saved")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=ORDER)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    for n in a.names:
        assess(n,a.device)
