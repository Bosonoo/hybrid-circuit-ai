"""Paired owner surface controls and held button evaluations."""
import argparse
import sys
from pathlib import Path
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import absence
import torch
import action_eval as ae
import assembly
import checkpoint as ck
import evaluate
import joint
from proximity import Wide
from rehearse import Rectified
import surface as s
import visits


class Resting(Rectified):
    """The coupling is internal and continuous. It cannot decode a glyph."""
    def contact(self,top,cues):
        signal=super().contact(top,cues)
        power=cues[...,:64].square().mean(-1,keepdim=True)
        level=(power/(.24**2)).clamp_max(1.)
        return self.switches.bias+level*(signal-self.switches.bias)


def candidate(item,device,arm):
    net,d=assembly.load(item,"cpu")
    if arm=="wide":
        net=joint.extra(net,Wide)
    elif arm=="energy":
        if type(net) is not Rectified:
            raise ValueError("V2BE requires a rectified parent")
        new=Resting(net.core.seed)
        new.load_state_dict(net.state_dict())
        new.core.refresh()
        net=new
    elif arm!="base":
        raise ValueError("Unknown intervention")
    return net.eval().to(device),d


def random_ink(n,seed,device):
    r=np.random.default_rng(seed+450001)
    shapes=r.integers(0,2,size=(n,8,8))
    glyphs=s.chart("cpu").numpy()
    assert not ((shapes[:,None]==glyphs[None]).all((-1,-2))).any()
    return .18+torch.as_tensor(shapes,dtype=torch.float32,device=device)*.64


@torch.no_grad()
def textures(net,device,path,groups=10,seed=3100021,batch=100):
    rows=[[],[],[]]
    runner=None
    for j in range(groups):
        code=seed+10*j*batch
        a,b=absence.pair(code,batch,device)
        noisy=random_ink(batch,code,device)
        c=a._replace(cue=noisy[:,None].expand(-1,2,-1,-1).clone())
        for idx,task in enumerate((a,b,c)):
            if runner is None:
                runner=ae.Loop(net,task)
            record=runner.run(task,s.start(net,task),128)
            rows[idx].extend(ae.analyse(task,record,batch*j))
    tables=[]
    for mode,rr in zip(("blank","foreign","texture"),rows):
        u=dict(name=mode,n=len(rr),hit=sum(x["seen"] for x in rr),raw=sum(x["wrong"] for x in rr),
             applied=sum(x["wrong_applied"] for x in rr),stuck=sum(x["held_after"] for x in rr),
             peak=max(x["peak"] for x in rr),ok=sum(x["ok"] for x in rr))
        tables.append(u)
        print(u,flush=True)
    ck.record(path,dict(seed=net.core.seed,origin=seed,tables=tables,rows=rows))


@torch.no_grad()
def extra_panel(net,device,path,origin=1900021):
    todo=ae.cases(500,1000)
    rows=[]
    ids=[]
    loop=None
    t=time.perf_counter()
    for j in range(0,len(todo),100):
        task=s.make(origin+10*j,todo[j:j+100],device,"dev")
        ids.append(evaluate.fingerprint(task.screen))
        if loop is None:
            loop=ae.Loop(net,task)
        trace=loop.run(task,s.start(net,task),128)
        rows.extend(ae.analyse(task,trace,j))
    tab=ae.summarize(rows)
    ck.record(path,dict(seed=net.core.seed,epoch=origin,full=True,new=True,shuffle=False,
              summary=tab,rows=rows,layouts=ids,elapsed=time.perf_counter()-t))
    print(path.name,tab,flush=True)


def suite(a,loader=candidate):
    net,d=loader(a.checkpoint,a.device,a.arm)
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    dev=a.device
    opts=dict(seed=net.core.seed,arm=a.arm,checkpoint=ck.reference(ck.locate(a.checkpoint)),device=dev,
             tests=a.tests,sources=ck.source(),stage=d["config"]["stage"],gap=1,os_input=False,
             sensor=type(net.retina).__name__,architecture=type(net).__name__)
    ck.record(out/"settings.json",opts)
    for test in a.tests:
        net.to(dev)
        if test=="absence":
            absence.audit(net,dev,out/"absence.json")
        elif test=="texture":
            textures(net,dev,out/"textures.json",seed=a.texture_seed)
        elif test=="short":
            ae.panel(net,dev,out/"panel_short.json")
        elif test=="actions":
            ae.panel(net,dev,out/"panel.json",full=True,new=True)
        elif test=="extra":
            extra_panel(net,dev,out/"panel_extra.json",a.epoch)
        elif test=="visits":
            result=visits.run(net,dev,a.scene)
            ck.record(out/"visits.json",dict(**opts,scene=a.scene,ground=True,**result))
            print("visits",result["summary"],flush=True)
        elif test=="hand":
            evaluate.panel_test(net,net.core.seed,out/"motion.json",dev,False,True)
        elif test in ("old","delay","full"):
            info=opts.copy()
            del info["arm"]
            info["intervention"]=a.arm
            joint.old(net,dev,"short" if test=="old" else test,out,info)
        elif test=="streams":
            joint.hand(net,dev,out,True,["learned"])
        else:
            raise ValueError(test)


def cli(arms=("base","energy","wide")):
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--arm",choices=arms,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--tests",nargs="+",required=True,
       choices=("absence","texture","short","actions","extra","visits","hand","old","delay","full","streams"))
    p.add_argument("--epoch",type=int,default=1900021)
    p.add_argument("--texture-seed",type=int,default=3100021)
    p.add_argument("--scene",type=int,default=870037)
    a=p.parse_args()
    if len(set(a.tests))!=len(a.tests) or len(set(a.tests)&{"old","delay","full"})>1:
        p.error("One instance of each test, one legacy examiner per run")
    return a


if __name__=="__main__":
    suite(cli())
