"""R3OD. Diagnostic with the beginning of the trajectory supplied externally."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ink_radial import Radial,CODE as PARENT,TAGS,SALTS as TEST
from ink_fit import load,modelsum,OUT,save
from ink_hand import prepare
from ink_world import held,STEPS,TOUCH,SIDE,HORIZON,STOP
from ink_report import replay,geometry,write,json

SALTS=(595171,256393)
CODE="R3OD"


def recover_previous(tag):
    prior=json.loads((OUT/PARENT/(tag+"_test.json")).read_text())
    result=[]
    for salt in TEST:
        arms=prior["panels"][f"{salt}_closed"]["actions"]
        for arm in arms:
            _,touch,after=arm.partition(str(TOUCH))
            repeat=(len(after)>6 and after[1:-2]==after[3:] and
                    (int(after[1])-int(after[2]))%8==4)
            result.append(bool(touch and repeat))
    return sum(result),len(result)


def panels(salt):
    world=held(salt,"closed")
    world.start=world.paths[:,0].clone()
    return world


def opening(world,side):
    first=world.paths[:,0]
    next_=world.paths[:,1] if side==1 else world.paths[torch.arange(len(first)),world.lengths-2]
    direction=next_-first
    return torch.tensor([STEPS.index(tuple(x)) for x in direction.tolist()])


def forced(world,dev):
    eyes=world.to(dev)
    n=len(world.start)
    shots=[]
    for side in (1,-1):
        first=opening(world,side).to(dev)
        offset=torch.tensor(STEPS,device=dev)[first]
        st=prepare(eyes.photo,eyes.start)
        st=st._replace(pressure=~st.pressure)
        for steps in range(5):
            p=(st.xy[:,1]*SIDE+st.xy[:,0])[:,None]
            st=st._replace(own=st.own.scatter(1,p,1.))
            assert (st.ink.gather(1,p)==1.).all()
            shots.append((side,steps,first,st))
            st=st._replace(last=offset,xy=st.xy+offset)
    return shots


@torch.inference_mode()
def diagnostic(tag,dev):
    net=load(tag,dev,Radial,PARENT)
    trials={}
    originals=recover_previous(tag)
    for salt in SALTS:
        world=panels(salt)
        shots=forced(world,dev)
        n=len(world.start)
        st=type(shots[0][-1])(*(torch.cat(v) for v in zip(*(k[-1] for k in shots),strict=True)))
        replies=[]
        for _ in range(HORIZON-1):
            command,st=net.step(st)
            replies.append(command)
        seq=torch.stack(replies,1).cpu()
        for j,(side,steps,first,_) in enumerate(shots):
            acts=[]
            for d,after in zip(first.tolist(),seq[n*j:n*(j+1)].tolist(),strict=True):
                text=str(TOUCH)+str(d)*steps+"".join(map(str,after))
                acts.append(text[:HORIZON])
            trials[f"{salt}_{int(side==1)}_{steps}"]=dict(actions=acts,proof=world.key())
        print(tag,salt,len(trials),flush=True)
    save(OUT/CODE/(tag+".json"),dict(tag=tag,model=modelsum(net),original=list(originals),cases=trials))


def report():
    rows=[]
    samples={k:panels(k) for k in SALTS}
    for tag in TAGS:
        record=json.loads((OUT/CODE/(tag+".json")).read_text())
        info=json.loads((OUT/PARENT/(tag+"_fit.json")).read_text())
        assert tag==record["tag"] and record["model"]==info["model"]
        assert list(recover_previous(tag))==record["original"]
        assert record["original"]==[256,256]
        for salt,world in samples.items():
            for side in (1,-1):
                opening_steps=opening(world,side).tolist()
                for supplied in range(5):
                    trial=record["cases"][f"{salt}_{int(side==1)}_{supplied}"]
                    assert world.key()==trial["proof"]
                    a=trial["actions"]
                    for text,d in zip(a,opening_steps,strict=True):
                        assert text.startswith(str(TOUCH)+str(d)*supplied)
                    hits,mark,_,_,_=replay(a,world,"closed")
                    scores=geometry(hits,mark,world.truth)
                    values={k:float(100*v.mean()) for k,v in scores.items()}
                    still=np.asarray([x[supplied+1]==str(d) for x,d in zip(a,opening_steps,strict=True)])
                    end=np.asarray([x.rstrip(str(STOP)) for x in a])
                    back=sum(len(x)>=supplied+9 and x[supplied+1:-2]==x[supplied+3:] and
                             (int(x[supplied+2])-int(x[supplied+1]))%8==4 for x in end)
                    bar=values["success1"]<=10 if supplied==1 else values["success1"]>=90
                    rows.append(dict(model=tag[0],seed=int(tag[-1]),salt=salt,direction=side,
                                supplied=supplied,continued=100*still.mean(),reversing=100*back/len(a),
                                **values,passed=int(bar) if supplied in (1,4) else ""))
        print(tag,record["original"],[(r["direction"],r["supplied"],r["success1"]) for r in rows[-10:]])
    write(OUT/CODE/"per_panel.csv",rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--report",action="store_true")
    a=ap.parse_args()
    torch.set_num_threads(1)
    if a.report:
        report()
    else:
        for t in TAGS:
            diagnostic(t,a.device)
