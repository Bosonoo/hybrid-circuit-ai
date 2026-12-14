"""Z1. Two facts for one answer. Ordinary generated text and position trace."""
from pathlib import Path
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json
from project import Spoken
from scenes import mask,SAY
from train import setup,clock
from alias_test import speak,QUIET,MOTION
from compose_panels import N,DEPTH,stories,forms_check
from compose_model import load,LayoutStream,Joined

SALT = 552901


def encode(y):
    return "".join(map(str,np.asarray(y,dtype=np.uint8)))


def observations(ask,done,path,view,qt,finish,speech):
    distance = np.linalg.norm(path[:,-10:,None,:2]-view.xy[:,None].astype(np.float32),axis=-1).max(1)
    def colour(radius):
        inside = distance<=radius
        assert (inside.sum(1)<=1).all()
        return np.where(inside.any(1),inside.argmax(1),3)
    named = np.array([SAY.index(a) if a in SAY[:3] and f else 3 for a,f in zip(ask,done)])
    return dict(said=encode(named),held=encode(colour(1.5)),fine=encode(colour(1.)),
                ended=encode(done),ack=encode(finish&(speech=="Okay.")),
                q_move=encode(qt[:,:,2].any(1)),q_ink=encode(qt[:,:,3].any(1)),
                move=encode(path[:,:,2].any(1)),ink=encode(path[:,:,3].any(1)))


def grade(ask,done,path,view,want,qt,m,kind):
    width = 4 if kind=="D" else 2
    n = len(ask)//width
    goal = view.goals(want)
    distance = np.linalg.norm(path[:,-10:,:2]-goal[:,None],axis=-1)
    exact = (np.array(SAY)[want]==ask)&done
    held = (distance<=1.5).all(1)
    both = exact&held
    right = (distance<=1.).all(1)
    groups = both.reshape(width,n).all(0)
    early = qt[:,:,2:].astype(bool).any(1)
    joint = early|m
    final = path[:,:,2:].astype(bool).any(1)
    return dict(n=len(ask),sets=n,sentence=int(exact.sum()),finished=int(done.sum()),
                held=int(held.sum()),both=int(both.sum()),groups=int(groups.sum()),
                within_one=int(right.sum()),q_move=int(early[:,0].sum()),q_ink=int(early[:,1].sum()),
                quiet=int((~joint.any(1)).sum()),move=int(final[:,0].sum()),ink=int(final[:,1].sum()),
                clean_right=int((both&~joint.any(1)&~final[:,1]).sum()))


def transfer(st,kind):
    keys = ("matrix",) if kind=="C" else ("metric","coupling")
    return st._replace(**{k:getattr(st,k).roll(N//2,0) for k in keys})


def measure(agent,kind,data,view,digest):
    device = agent.device
    assert len(data)==N
    n = N//(4 if kind=="D" else 2)
    selected = range(0,N,n)
    target = np.array([z["target"] for z in data])
    hand = torch.as_tensor(view.start,device=device)
    rgb = view.raster(mask(target,np.full(N,3)),device)
    st = agent.net.start(N)
    rows = [list(k) for k in zip(*(z["rows"] for z in data))]
    early = torch.zeros(N,2,device=device,dtype=torch.bool)
    sample = dict(past=[[] for _ in selected],answer_key=[data[i]["key"] for i in selected],branches={})
    result = dict(n=N,depth=DEPTH[kind],inputs=digest)
    count = 0
    for j,col in enumerate(rows[:-2]):
        st,hand,r,f,path = speak(agent,col,st,hand)
        early |= path[:,:,2:].bool().any(1)
        count += int((f&(r==np.array([z["acks"][j] for z in data]))).sum())
        for k,i in enumerate(selected):
            sample["past"][k].append([col[i],r[i],bool(f[i])])
    m = early.cpu().numpy()
    result.update(ack=count,ack_n=N*(len(rows)-2),early_move=int(m[:,0].sum()),early_ink=int(m[:,1].sum()))
    # Isolated probe. Step from the stored state without ever returning
    # its reply or its updated state to an ordinary trial.
    query = [z["probe"] for z in data]
    copies = st._replace(**{k:getattr(st,k).clone() for k in st._fields})
    _,_,ans,ok,_ = speak(agent,query,copies,hand.clone())
    result.update(names=int((ok&(ans==np.array([z["expected"] for z in data]))).sum()))
    result["key"] = encode(target)
    result["events"] = dict(motion=encode(m[:,0]),ink=encode(m[:,1]),
                            names=encode(ok&(ans==np.array([z["expected"] for z in data]))))
    sample["probe"] = [[query[i],ans[i],bool(ok[i]),data[i]["expected"]] for i in selected]
    modes = ["full"]
    if kind in ("C","G"):
        modes += ["donor"]
        if isinstance(agent.net,Joined):
            modes += ["mute"]
    for mode in modes:
        donor = mode=="donor"
        state = transfer(st,kind) if donor else st
        if mode=="mute":
            agent.net.mute = True
        try:
            branch,at,sound,done,first = speak(agent,rows[-2],state,hand)
            _,_,speech,finish,last = speak(agent,rows[-1],branch,at,rgb,MOTION)
        finally:
            if mode=="mute":
                agent.net.mute = False
        paths = last.cpu().numpy()
        question = first.cpu().numpy()
        def against(y):
            return grade(sound,done,paths,view,y,question,m,kind)
        y = np.roll(target,N//2) if donor else target
        out = against(y)
        if donor:
            assert np.all(y!=target)
            out["original"] = against(target)
        out["ack"] = int((finish&(speech=="Okay.")).sum())
        out["events"] = observations(sound,done,paths,view,question,finish,speech)
        sample["branches"][mode] = [
            dict(question=rows[-2][i],said=sound[i],done=bool(done[i]),
                 action=rows[-1][i],reply=speech[i],finish=bool(finish[i]),
                 expected=SAY[y[i]],centres=view.xy[i].tolist(),start=view.start[i].tolist(),
                 before=question[i].astype(float).round(3).tolist(),
                 path=paths[i].astype(float).round(3).tolist()) for i in selected]
        result[mode] = out
    return result,sample


@torch.inference_mode()
def evaluate(name,d,device,prefix,source=None,loader=load,session=LayoutStream,salt=SALT,build=stories):
    c = Spoken(d)
    net,meta = loader(name,c,device,source or prefix)
    agent = session(net,c)
    result = dict(started=clock(),meta=meta,name=name,salt=salt,quiet=QUIET,motion=MOTION,
                  readings=net.budget,added=isinstance(net,Joined))
    examples = {}
    for kind in DEPTH:
        inputs = build(kind,int(name[1]),d,Spoken(d),salt)
        result[kind],examples[kind] = measure(agent,kind,*inputs)
        print(clock(),prefix,name,kind,"recorded",flush=True)
    result["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_both_examples.json",examples,compact=True)
    save_json(WORK/f"{prefix}_{name}_both_result.json",result)


def check(d):
    print(forms_check(d),"held forms")
    for seed in (1,2,3):
        for kind in DEPTH:
            rows,v,sha = stories(kind,seed,d,Spoken(d),SALT)
            y = np.array([z["target"] for z in rows])
            who = np.array(SAY)[y]
            path = np.zeros((N,MOTION,4),np.float32)
            path[:,:,:2] = v.goals(y)[:,None]
            path[:,:-10,2] = 1.
            q = np.zeros((N,QUIET,4),np.float32)
            m = np.zeros((N,2),bool)
            stop = np.ones(N,bool)
            score = lambda:grade(who,stop,path,v,y,q,m,kind)
            sets = N//(4 if kind=="D" else 2)
            perfect = score()
            assert perfect["groups"]==sets and perfect["clean_right"]==N
            stop[0] = False
            path[1,-10,0] += 1.5
            path[2,-1,0] += 1.51
            who[3] = "No."
            m[4,1] = True
            q[4:6,1,2] = 1.
            path[6,-1,3] = 1.
            rough = score()
            assert rough["groups"]==sets-3 and rough["clean_right"]==N-6
            assert rough["within_one"]==N-2 and rough["quiet"]==N-2
            if kind!="D":
                path[:,:,:2] = v.goals(np.roll(y,N//2))[:,None]
                assert score()["held"]==score()["groups"]==0
        print("World, counterfactual groups, movement and counting",seed)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--stage",default="both")
    ap.add_argument("--prefix",default="Z1")
    ap.add_argument("--source")
    ap.add_argument("--device",default="cuda")
    opt = ap.parse_args()
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    setup(opt.device)
    if opt.runs==["check"]:
        check(d)
    else:
        stages = dict(all=["alias","pictures","retention","follow","sessions"],
                      cpu=["language","memory"],vision=["sequence"])
        for name in opt.runs:
            for mode in stages.get(opt.stage,[opt.stage]):
                if mode=="both":
                    evaluate(name,d,opt.device,opt.prefix,opt.source)
                elif mode=="layout":
                    from spatial_test import evaluate as layout
                    layout(name,d,p,opt.device,opt.prefix,load,LayoutStream)
                elif mode=="route":
                    from route_test import evaluate as route
                    route(name,d,opt.device,opt.prefix,load,LayoutStream)
                elif mode=="social":
                    from social_test import evaluate as exchange
                    exchange(name,d,p,opt.device,opt.prefix,opt.prefix,load,LayoutStream)
                elif mode=="alias":
                    from alias_test import evaluate as alias
                    alias(name,d,Spoken(d),opt.device,opt.prefix,load,LayoutStream)
                else:
                    from integrated_test import run
                    run([name],mode,opt.device,opt.prefix,load,LayoutStream)
