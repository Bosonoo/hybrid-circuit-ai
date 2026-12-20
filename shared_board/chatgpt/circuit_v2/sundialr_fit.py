"""SUNDIALR. Train with multiple sample rates. Compare against the original weights."""
from pathlib import Path
import argparse
from hashlib import sha256
import time
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sundialr_world import code,seal,sign,HOLD,PANELS,NOVEL,STEPS,course,panel,CYCLE
from sundial_fit import (setup,INITIAL,ARMS,new,optimizer,update,snapshot,assess,receipt,
   load,weights,digest,raw_weights,store,settings as first_settings)
from book_train import assign

LOCK="5af01319dbf36da29b00d5d3231081e348fb7df92894400ec5047809b1e5081b"


def settings(arm,i):
    q=first_settings(arm,i)
    q.update(seal=LOCK,hold=HOLD,cycle=list(CYCLE),panels=list(PANELS))
    q["code"].update({k:receipt(k) for k in ("sundialr_fit","sundialr_world")})
    return q


def control(root,path,arm,i):
    src=root/("v2sundial"+arm+str(i))
    cfg=load(src/"settings.json")
    fit=load(src/"fit.json")
    assert cfg==first_settings(arm,i) and fit["config"]==sign(cfg)
    model=new(arm,i)
    assign(src/"final.f32",model)
    assert digest(src/"final.f32")==raw_weights(model)==fit["sha"]
    model.eval()
    for name in ("normal",*NOVEL):
        out=path/("control_"+name+".json")
        if not out.exists():
            store(out,dict(source=digest(src/"fit.json"),**assess(model,panel(name))))
        v=load(out)
        assert v["source"]==digest(src/"fit.json")
        if name=="normal":
            earlier=load(src/"normal.json")
            assert all(v[k]==earlier[k] for k in earlier if k!="seconds")


def train(arm,i):
    model=new(arm,i)
    opt=optimizer(model)
    before=time.monotonic()
    results=[]
    restarts=[]
    trips=sha256()
    for k in range(1,STEPS+1):
        data=course(i,k)
        trips.update(code(data).encode())
        loss=update(model,opt,data)
        results.append(dict(step=k,frames=data.light.size(1),**loss))
        if k==100:
            saved=snapshot((model.state_dict(),opt.state_dict(),torch.get_rng_state()))
            twin=new(arm,i)
            twin.load_state_dict(saved[0])
            alt=optimizer(twin)
            alt.load_state_dict(saved[1])
            torch.set_rng_state(saved[2])
        if 100<k<=110:
            assert update(twin,alt,data)==loss
            for p,q in zip(model.parameters(),twin.parameters(),strict=True):
                assert torch.equal(p,q)
                a,b=opt.state[p],alt.state[q]
                assert set(a)==set(b) and all(torch.equal(a[n],b[n]) for n in a)
            restarts.append(k)
        if k in (1,110,600,STEPS):
            print(arm,i,k,round(loss["loss"],4),round(time.monotonic()-before,1),flush=True)
    return model,dict(seconds=time.monotonic()-before,updates=results,restart=restarts,course=trips.hexdigest())


def execute(root,seed,arm):
    setup("cpu",INITIAL+seed)
    assert seal()==LOCK
    path=root/("v2sundialr"+arm+str(seed))
    path.mkdir(exist_ok=True)
    config=path/"settings.json"
    spec=settings(arm,seed)
    if not config.exists():
        store(config,spec)
    assert load(config)==spec
    control(root,path,arm,seed)
    out=path/"fit.json"
    file=path/"final.f32"
    if not out.exists():
        model,meta=train(arm,seed)
        if not file.exists():
            weights(file,model)
        assert digest(file)==raw_weights(model)
        store(out,dict(sha=digest(file),config=sign(spec),**meta))
    else:
        model=new(arm,seed)
        assign(file,model)
    info=load(out)
    assert info["config"]==sign(spec) and info["sha"]==digest(file)==raw_weights(model)
    model.eval()
    for task in PANELS:
        dest=path/(task+".json")
        if not dest.exists():
            store(dest,dict(source=digest(out),**assess(model,panel(task))))
        assert load(dest)["source"]==digest(out)
    print(arm,seed,digest(file),"verified",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("arm",choices=ARMS)
    execute(**vars(cli.parse_args()))
