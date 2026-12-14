"""HC. Full inference, observation and two coupling-only controls."""
from pathlib import Path
import sys
import hashlib
import json
import argparse
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import numpy as np
import associations
from associations import advance,Links
from meaning import update,FLOOR
from hc_panels import check,prepare,SALT,PANELS,N
from alias_test import speak,load,Linked,score,QUIET,MOTION
from scenes import SAY
from project import Spoken
from assemble import digest
from lessons import WORK,load_json,save_json
from train import setup,clock

B = 2*N
METHODS = dict(normal=0.,change=FLOOR)


def bounds(x):
    a = x.flatten().cpu().numpy()
    return dict(max=float(a.max()),median=float(np.median(a)),mean=float(a.mean()))


def offline(signal,base,links,swaps,floor,transform=None):
    # A second calculation in float64, never used to answer anything.
    def replay(data):
        p,m = (x.double() for x in base)
        for k,v,g in data:
            raw = k.double() if transform is None else transform(k.double(),v.double())
            x = raw.unsqueeze(2)
            z = p.bmm(x)
            rate = .025/g.double().clamp_min(1e-100).unsqueeze(-1)
            transpose = x.transpose(1,2)
            h = z+floor*x
            p = p-z.bmm(z.transpose(1,2))/(rate+transpose.bmm(z))
            m = m+h.bmm(v.double()[:,None]-transpose.bmm(m))/(rate+transpose.bmm(h))
        return p,m
    forward = replay(signal)
    reverse = replay(reversed(signal))
    def diff(first,second):
        return {k:bounds((x-y).abs().flatten(1).amax(1))
                for k,x,y in zip(("P","M"),first,second)}
    out = dict(reconstruction=diff(links,forward),reverse=diff(reverse,forward))
    if swaps is not None:
        rows = torch.arange(N,device=base.metric.device)
        a,b = torch.as_tensor(swaps,device=rows.device).T
        cols = torch.arange(len(signal),device=rows.device).expand(N,-1).clone()
        cols[rows,a] = b
        cols[rows,b] = a
        matched = {}
        for name,fields in zip(("key","value","strength"),zip(*signal)):
            x,y = torch.stack(fields,1).chunk(2)
            matched[name] = bounds((x-y[rows[:,None],cols]).abs().amax(2))
        out["aligned"] = matched
        k,v,g = [torch.stack(values,1) for values in zip(*signal)]
        if transform is not None:
            k = transform(k,v)
        def inner(x):
            return bounds((x[rows,a]*x[rows,b]).sum(1))
        out["two_meanings"] = dict(key_dot=inner(k),value_dot=inner(v),
                                   strength_first=bounds(g[rows,a]),strength_last=bounds(g[rows,b]))
        out["partner"] = diff([v[:N] for v in links],[v[N:] for v in links])
    return out


def assess(sound,ended,action,view,want):
    path = action[:,:,:2]
    out = score(sound,ended,path,action[:,:,2]>0,action[:,:,3]>0,view,want,None)
    def word(t):
        return (sound==np.array(SAY)[t]) & ended
    correct = word(want)
    within = (np.linalg.norm(path[:,-10:]-view.goals(want)[:,None],axis=2)<=1.5).all(1)
    out["spoken_pairs"] = int((correct[:N]&correct[N:]).sum())
    out["hold_pairs"] = int((within[:N]&within[N:]).sum())
    out["first_half"] = int(correct[:N].sum())
    out["second_half"] = int(correct[N:].sum())
    if not np.array_equal(want[:N],want[N:]):
        alt = np.roll(want,N)
        out["opposite"] = int(word(alt).sum())
        out["neither"] = int((~(word(alt)|correct)).sum())
    return out


def run(agent,kind,batch,method,transform=None,one=False):
    floor = METHODS[method]
    rows,want,view,proof,swaps = batch
    columns = list(map(list,zip(*rows)))
    dev = agent.device
    live = agent.net.start(B)
    base = live.links
    pos = torch.as_tensor(view.start,device=dev)
    still = torch.zeros(B,2,device=dev,dtype=torch.bool)
    samples = dict(truth=proof,statements=[[],[]],turns={})
    ack = 0
    records = []
    parity = []
    def operation(k,v,g,links):
        records.append((k,v,g))
        direction = k if transform is None else transform(k,v)
        x = update(direction,v,g,links,floor)
        if not floor:
            reference = advance(direction,v,g,links)
            parity.extend([(u==r).all() for u,r in zip(x,reference)])
        return x
    result = {}
    with patch.object(associations,"advance",operation):
        for texts in columns[:-2]:
            live,pos,sound,done,act = speak(agent,texts,live,pos)
            still |= act[:,:,2:].bool().any(1)
            ack += int(((sound=="Okay.")&done).sum())
            for i in (0,1):
                samples["statements"][i].append([texts[i*N],sound[i*N],bool(done[i*N])])
        assert len(records)==len(columns)-2
        result["analysis"] = offline(records,base,live.links,swaps,floor,transform)
        q,go = columns[-2:]
        rgb = view.raster(np.ones((B,3),bool),dev)
        controls = ["full","donor","erase"] if kind=="T" else ["full"]
        if kind=="T" and one:
            controls.append("one")
            assert agent.net.budget==12
        if "one" in controls:
            def current():
                return digest(dict(live._asdict(),hand_position=pos))[:32]
            result["before"] = current()
        for intervention in controls:
            if "one" in controls:
                assert result["before"]==current()
            state = live
            if intervention=="donor":
                state = live._replace(coupling=live.coupling.roll(N,0))
            if intervention=="erase":
                state = live._replace(coupling=torch.zeros_like(live.coupling))
            budget = agent.net.budget
            try:
                if intervention=="one":
                    agent.net.budget = 1
                passed,at,sound,done,first = speak(agent,q,state,pos)
                _,_,response,complete,last = speak(agent,go,passed,at,rgb,MOTION)
            finally:
                agent.net.budget = budget
            targets = np.roll(want,N) if intervention=="donor" else want
            a = last.cpu().numpy()
            stats = assess(sound,done,a,view,targets)
            if intervention=="donor":
                stats["original"] = assess(sound,done,a,view,want)
            early = still | first[:,:,2:].bool().any(1)
            stats.update(quiet=int((~early.any(1)).sum()),early_move=int(early[:,0].sum()),
                         early_ink=int(early[:,1].sum()),ack=int(((response=="Okay.")&complete).sum()))
            result[intervention] = stats
            samples["turns"][intervention] = [dict(question=q[i],reply=sound[i],ended=bool(done[i]),
                move=go[i],ack=response[i],complete=bool(complete[i]),expected=SAY[targets[i]],
                xy=view.xy[i].tolist(),path=a[i,:,:2].astype(float).round(3).tolist()) for i in (0,N)]
        if "one" in controls:
            result["after"] = current()
            assert result["after"]==result["before"]
    assert associations.advance is advance
    if not floor:
        assert len(parity)==2*(len(columns)-2+2*len(controls))
        assert torch.stack(parity).all().item()
        result["parity"] = len(parity)
    result.update(ack=ack,ack_n=B*(len(columns)-2))
    return result,samples


@torch.inference_mode()
def evaluate(name,d,c,device):
    model,meta = load(name,c,device,"H1R")
    agent = Linked(model,c)
    row = dict(name=name,meta=meta,weights=digest(model.state_dict()),started=clock(),salt=SALT,
               methods=METHODS,motion=MOTION,quiet=QUIET)
    examples = {}
    for kind in PANELS:
        batch = prepare(kind,int(name[1]),d,c)
        rows,want,view,_,_ = batch
        h = hashlib.sha256(json.dumps(rows).encode())
        for x in (want,*view):
            h.update(x.tobytes())
        row[kind] = dict(inputs=h.hexdigest(),length=len(rows[0]))
        examples[kind] = {}
        for method in METHODS:
            row[kind][method],examples[kind][method] = run(agent,kind,batch,method)
        print(clock(),"HC",name,kind,"recorded",flush=True)
    assert row["weights"]==digest(model.state_dict())
    row["ended"] = clock()
    save_json(WORK/f"HC_{name}_examples.json",examples,compact=True)
    save_json(WORK/f"HC_{name}_result.json",row)


def artificial(d,c,device):
    check(d,c)
    _,want,view,_,swaps = prepare("M",3,d,c)
    def artificial_path(target):
        return np.pad(np.repeat(view.goals(target)[:,None],MOTION,axis=1),((0,0),(0,0),(0,2)))
    good = np.array(SAY)[want]
    ok = np.ones(B,bool)
    perfect = assess(good,ok,artificial_path(want),view,want)
    assert perfect["both"]==B and perfect["spoken_pairs"]==perfect["pairs"]==N
    other = np.roll(want,N)
    fail = assess(np.roll(good,N),ok,artificial_path(other),view,want)
    assert fail["opposite"]==B and fail["both"]==fail["spoken_pairs"]==fail["pairs"]==0
    assert assess(good,~ok,artificial_path(want),view,want)["sentence"]==0
    k = torch.eye(3,device=device)[0].expand(B,-1)
    v = torch.eye(3,device=device)
    data = []
    for j in range(12):
        x = torch.tensor([(row[-1]==j) for row in swaps],device=device).long()
        y = torch.tensor([(row[0]==j) for row in swaps],device=device).long()
        data.append((k,v[torch.cat((x,y))],torch.ones_like(k[:,:1])))
    base = Links(v.expand(B,3,3),torch.zeros_like(v).expand(B,3,3))
    for floor in METHODS.values():
        links = base
        for signals in data:
            ref = advance(*signals,links)
            links = update(*signals,links,floor)
            assert floor or all(torch.equal(x,y) for x,y in zip(ref,links))
        out = offline(data,base,links,swaps,floor)
        assert out["reconstruction"]["M"]["max"]<1e-5
        assert all(item["max"]==0 for item in out["aligned"].values())
        assert (out["reverse"]["M"]["max"]>.1)==bool(floor)
    print("HC scorer, aligned inputs, replay, order dependence and original parity checked on artificial data.")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    if a.names==["check"]:
        artificial(d,c,a.device)
    else:
        for name in a.names:
            evaluate(name,d,c,a.device)
