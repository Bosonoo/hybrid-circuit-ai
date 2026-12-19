"""BAND R. Keep the teacher and exposure, fit a shared visual difference axis."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from fit_comparison import build as base_build, CONFIG, assess, decode, learn, ck, fp, now, read, write
import band_school as band
from fit_comparison import Rival
from axis_voice import Opponent,Axis


class AxisRival(Opponent,Rival):
    pass



def records(rows):
    h=hashlib.sha256()
    for x in rows:
        h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()


def build(checkpoint,method):
    model,settings,previous=base_build(checkpoint,method)
    seed=settings["seed"]
    base="v2compare"+method+str(seed)
    past=json.loads((ck.private(base)/"comparison.json").read_bytes())
    assert past["digest"]==previous and past["steps"]==CONFIG["steps"]
    before=model
    model=AxisRival() if method=="gru" else Axis()
    status=model.load_state_dict(before.state_dict(),strict=False)
    assert status.missing_keys==["axis"] and not status.unexpected_keys
    settings["parameters"]+=3
    assert sum(p.numel() for p in model.parameters())==settings["parameters"]
    modules=ck.source()
    meta=dict(**settings,reference=past["checkpoint"],original=past["sha256"],
              training_hash=past["practice"],heldout=band.ORIGIN,half_width=band.RADIUS,
              added_modules={k:modules[k] for k in ("axis_voice.py","fit_axis.py","band_school.py")})
    return model,meta,hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()


def paired(model,metadata,training):
    old=base_build(metadata["parent"],metadata["method"])[0]
    reference=metadata["reference"]
    assert metadata["original"]==fp(reference)
    snapshot=read(reference,"cpu")
    old.load_state_dict(snapshot["state"],strict=True)
    seed=metadata["seed"]
    before=assess(old,seed)
    parent=json.loads((ck.locate(reference).parent/"comparison.json").read_bytes())
    assert before["examples"]==parent["examples"]
    ordinary=band.school.batch(CONFIG["steps"],seed)
    assert records(ordinary)==metadata["training_hash"]
    for i in (0,1,3,4):
        assert torch.equal(ordinary[i],training[i])
    assert torch.equal(ordinary[2][:,:50],training[2][:,:50])
    both=torch.cat((training[2][:,20:],ordinary[2][:,20:]),1).numpy().reshape(-1,3)
    x,target,change,hashcode,aliases=band.challenge(seed,both)
    earlier=band.school.held(seed,"continuous")[0][2]
    seen=set(map(bytes,both.astype("<f4")))
    overlap=sum(bytes(x) in seen for x in earlier.numpy().astype("<f4"))
    keep=decode(old,x,"keep")
    new=decode(model,x,"keep")
    rows=[dict(j=j,change=float(move),target=y,reference=p,trial=q)
          for j,(move,y,p,q) in enumerate(zip(change,target,keep,new,strict=True))]
    return dict(examples=rows,token=hashcode,baseline=before["scores"],replaced=aliases,prior_overlap=overlap,
              previous=sum(r["reference"]==r["target"] for r in rows),
              trial=sum(r["trial"]==r["target"] for r in rows))

def run(a):
    model,settings,digest=build(a.checkpoint,a.method)
    opt=torch.optim.Adam(model.parameters(),lr=CONFIG["lr"],foreach=False)
    seed=settings["seed"]
    batch=band.batch(CONFIG["steps"],seed)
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
        ck.record(folder/"replay.json",dict(**outcome,replay_target=compare,delta=delta,
                          identical=state["replay"]==other["replay"]))
        print("Restart",delta)
        assert delta==0.
    elif until==CONFIG["steps"]:
        path=ck.private("v2band"+a.method+str(seed))/"band.json"
        baseline=json.loads(path.read_bytes())
        assert baseline["practice"]==lesson and baseline["steps"]==len(updates)
        outcome["axis"]=model.unit().detach().tolist()
        measured=assess(model.eval(),seed)
        extra=paired(model,settings,batch)
        for k in ("previous","token","prior_overlap","replaced","baseline"):
            assert extra[k]==baseline["near"][k]
        ck.record(folder/"axis.json",dict(**outcome,**measured,near=extra))
        print("boundary",extra["previous"],extra["trial"],flush=True)
        print(measured["passed"],{k:v["correct"] for k,v in measured["scores"].items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--method",choices=("inherit","gru"),required=True)
    p.add_argument("--until",type=int,choices=(100,500,1000),default=1000)
    p.add_argument("--resume")
    p.add_argument("--verify",action="store_true")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(p.parse_args())
