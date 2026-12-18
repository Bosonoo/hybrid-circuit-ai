"""Same examples in each comparison, judged after the last optimizer step."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
from torch.nn import functional as F

import assembly
import checkpoint as ck
from compare_voice import Comparison,contrast,sense
import compare_school as school
from core import VOCAB
from fit_mature import parent_check
from fourth_line import Open
from page_fit import symbols
from trainer import now
from visit_full import fp,read,write


CONFIG=dict(steps=1000,lr=.004,optimizer="Adam",clip=1.,batch=80,noise=.0015,practice=school.TRAIN,
        held=school.HELD,band=school.BAND,min_sep=school.GAP,role="teacher",keys="teacher",
        visual=False,optimizer_schedule="constant",saves=[100,500,1000])
MODULES=("fit_comparison.py","compare_voice.py","compare_school.py","speak_light.py","gamut_world.py",
         "visits.py","pause_school.py","page_fit.py")


class Rival(nn.Module):
    """Equal-exposure diagnostic, never packaged into a circuit."""
    def __init__(self):
        super().__init__()
        self.cell=nn.GRUCell(VOCAB+9,75)
        self.outlet=nn.Linear(75,VOCAB)

    def forward(self,v,role,rgb,feedback,difference):
        return self.cell(sense(role,rgb,feedback,difference),v)


def initial(model,n):
    return torch.zeros(n,model.outlet.in_features),torch.zeros(n,VOCAB)


def learn(model,optimizer,rows):
    role,rgb,prior,active,target=rows
    delta=contrast(rgb,prior,active)
    voltage,feedback=initial(model,len(rgb))
    tape=[]
    for letter in target.unbind(1):
        voltage=model(voltage,role,rgb,feedback,delta)
        tape.append(model.outlet(voltage))
        feedback=F.one_hot(letter.clamp_min(0),VOCAB).float()
    loss=F.cross_entropy(torch.stack(tape,1).flatten(0,1),target.flatten())
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG["clip"],error_if_nonfinite=True)
    optimizer.step()
    return [float(loss.detach()),float(norm)]


@torch.no_grad()
def decode(model,values,mode):
    role,rgb,prior,active=values
    if mode=="exchange":
        prior=prior.reshape(10,10,3).roll(1,1).reshape(-1,3)
    delta=contrast(rgb,prior,active)
    if mode=="erase":
        delta[:,1:]=0.
    voltage,feedback=initial(model,len(rgb))
    ids=[]
    for _ in range(40):
        voltage=model(voltage,role,rgb,feedback,delta)
        choice=model.outlet(voltage).argmax(1)
        feedback=F.one_hot(choice,VOCAB).float()
        ids.append(choice)
    alphabet=symbols()
    def string(row):
        z=""
        for j in row:
            if j==0:
                return z
            z+=alphabet[j]
        return z+"[limit]"
    return [string(t) for t in torch.stack(ids,1).tolist()]


def assess(model,seed):
    scores={}
    examples=[]
    for label,source in (("prior","prior"),("swatch","swatch"),("erase","swatch"),
                         ("exchange","swatch"),("continuous","continuous")):
        x,t=school.held(seed,source)
        said=decode(model,x,label)
        changed=(t[:])
        if label=="exchange":
            changed=[t[i//10*10+(i-1)%10] for i in range(len(t))]
        gold=sum(a==b for a,b in zip(said,t,strict=True))
        switched=sum(a==b for a,b in zip(said,changed,strict=True))
        score=dict(n=len(t),correct=gold,exchanged=switched)
        if source=="swatch":
            score.update(red_yellow=said[3]==t[3],red_black=said[8]==t[8])
        if label!="prior":
            names=("darker","lighter","About")
            for k in names:
                pos=[j for j in range(len(t)) if k in t[j]]
                score[k.lower()]=[sum(said[j]==t[j] for j in pos),len(pos)]
        scores[label]=score
        for i,(want,got) in enumerate(zip(t,said,strict=True)):
            examples.append(dict(group=label,i=i,goal=want,issued=got,switched=changed[i]))
    s=scores["swatch"]
    ok=(s["correct"]>=95 and scores["prior"]["correct"]==20 and s["red_yellow"] and
        s["red_black"] and scores["continuous"]["correct"]>=540 and
        s["correct"]-scores["erase"]["correct"]>=20 and scores["exchange"]["exchanged"]>=95)
    return dict(passed=ok,scores=scores,examples=examples)


def build(checkpoint,method):
    parent=parent_check(checkpoint,"open.json")
    assert parent["verified"] and parent["grades"]["shared"]
    seed=parent["seed"]
    net,_=assembly.load(checkpoint,"cpu")
    assert type(net) is Open and net.core.seed==seed
    ck.initialise(school.TRAIN+seed)
    model=Rival() if method=="gru" else Comparison()
    if method=="inherit":
        model.receive(net.voice)
    keys=ck.source()
    settings=dict(seed=seed,parent=checkpoint,source=parent["sha256"],method=method,
         parameters=sum(p.numel() for p in model.parameters()),config=CONFIG,
         modules={m:keys[m] for m in MODULES})
    digest=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    return model,settings,digest


def run(a):
    model,settings,digest=build(a.checkpoint,a.method)
    opt=torch.optim.Adam(model.parameters(),lr=CONFIG["lr"],foreach=False)
    seed=settings["seed"]
    batch=school.batch(CONFIG["steps"],seed)
    h=hashlib.sha256()
    for t in batch:
        h.update(t.contiguous().numpy().tobytes())
    lesson=h.hexdigest()
    begin=0
    compare=None
    if a.resume:
        previous=read(a.resume,"cpu")
        assert previous["digest"]==digest and previous["practice"]==lesson
        model.load_state_dict(previous["state"])
        opt.load_state_dict(previous["optimizer"])
        ck.restore(previous["random"],"cpu")
        begin=previous["step"]
    if a.verify:
        assert begin==100
        compare=ck.reference(ck.locate(a.resume).with_name("u000110.pt"))
    until=110 if a.verify else a.until
    assert until>begin
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(**settings,digest=digest,practice=lesson,first=begin+1,last=until,resume=a.resume,
        device="cpu",os_input=False,usd=0,verify=a.verify)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    print("Run",a.method,seed,settings["parameters"],begin+1,until,lesson[:12],flush=True)
    started=time.perf_counter()
    updates=[]
    replay=[]
    for index in range(begin,until):
        result=learn(model,opt,(t[index] for t in batch))
        updates.append(result)
        step=index+1
        if 100<step<=110:
            replay.append(result)
        if step%100==0 or step==110:
            elapsed=time.perf_counter()-started
            print(step,round(result[0],6),round(result[1],4),round(elapsed,2),flush=True)
            ck.log(folder/"progress.jsonl",dict(step=step,loss=result[0],norm=result[1],elapsed=elapsed))
        if step in [100,110,500,1000]:
            state=dict(digest=digest,step=step,state=model.state_dict(),optimizer=opt.state_dict(),
                       scheduler="constant",practice=lesson,random=ck.rng("cpu"),replay=replay)
            pt=write(folder,f"u{step:06d}",state)
            stored=read(pt,"cpu")
            assert ck.differences(state,stored)==0.
    duration=time.perf_counter()-started
    outcome=dict(**meta,checkpoint=pt,sha256=fp(pt),seconds=duration,
                 first_loss=updates[0][0],last_loss=updates[-1][0],
                 max_grad=max(z[1] for z in updates),steps=len(updates))
    if compare:
        other=read(compare,"cpu")
        delta=ck.differences(state,other)
        ck.record(folder/"replay.json",dict(**outcome,reference=compare,delta=delta,
                          identical=state["replay"]==other["replay"]))
        print("Restart",delta)
        assert delta==0.
    elif until==CONFIG["steps"]:
        measured=assess(model.eval(),seed)
        ck.record(folder/"comparison.json",dict(**outcome,**measured))
        print(measured["passed"],{k:v["correct"] for k,v in measured["scores"].items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--method",choices=("inherit","fresh","gru"),required=True)
    p.add_argument("--until",type=int,choices=(100,500,1000),default=1000)
    p.add_argument("--resume")
    p.add_argument("--verify",action="store_true")
    run(p.parse_args())
