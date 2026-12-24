"""WINGSPAR. One-factor comparison, no operating system input."""
from pathlib import Path
import argparse,sys,json
from time import monotonic
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import signpostr_train as old
import signpostr_run as base
from signpost_train import (setup,material,count,learn,update,raw_weights,signature,digest,weights,
    assign,atomic,store,FIXED,STEPS,KINDS)
from wingspar_cell import Spar,fixture,ARMS
from wingspar_world import seal
from wingspar_trial import trial,score,TESTS
from signpost_world import stamp
from signpostr_run import read

SEAL="4f2e150e4256da3094f076aca58ace831caf1f0758fad48ba22e428a33b8046e"
STAGES=("check","pre","fit","exam","replay")


def scripts():
    return {**old.files(),**{k:digest(Path(__file__).with_name(k+".py"))for k in
       ("signpostr_run","signpost_run","signpost_grade","wingspar_cell","wingspar_world",
        "wingspar_trial","wingspar_run","galley_run")}}


def site(root,i,kind,arm):return root/f"v2wingspar{i}"/kind/arm


def new(kind,arm,i):
    setup("cpu",FIXED+i)
    return Spar(kind,arm)


def write(p,obj):
    if p.exists():assert read(p)==obj
    else:store(p,obj)


def validate(root,i,kind):
    net,hand,par=old.restore(root,kind,i)
    src=old.directory(root,kind,i)
    prior=read(src/"result.json")
    assert len(prior["steps"])==STEPS==1600 and raw_weights(net)==prior["parameters"]
    assert prior["settings"]==signature(par) and par["engine"]==str(torch.__version__)
    v=dict(engine=par["engine"],previous=digest(src/"result.json"),practice=prior["course"],
       oldmodel=prior["parameters"],initial=par["model"],hand=raw_weights(hand),prior=prior["settings"],
       seed=i,kind=kind,tests=SEAL,code=scripts(),budget=sum(p.numel() for p in net.parameters()),state=66,steps=STEPS,
       batch=par["batch"],lr=par["lr"],wd=par["wd"],betas=par["betas"],clip=1.)
    assert signature(seal())==SEAL and par["hand"]==v["hand"] and v["budget"]==par["count"]
    return v,hand,prior


def check(root,i,kind,v,hand,prior):
    fixture()
    train=material()[0]
    result={}
    for a in ARMS:
        net=new(kind,a,i)
        assert raw_weights(net)==v["initial"] and count(net)==v["budget"]
        data=update(train,net,learn(net),i,1)
        assert data["course"]==prior["steps"][0]["course"]
        if a=="dense":assert data==prior["steps"][0]
        with torch.inference_mode():
            waves,log=trial(net,hand,"eight","fresh")
            stats,_,pairs=score("eight",log,waves,"fresh")
            assert stats["groups"]==128 and stats["trials"]==256*11
        result[a]=data["parameters"]
    assert len(set(result.values()))==4
    print("WINGSPAR",i,kind,"check",len(result),v["budget"],flush=True)


def begin(p,cfg,prior):
    if (p/"pre.json").exists():return
    t=monotonic()
    i,kind,a=cfg["seed"],cfg["kind"],cfg["arm"]
    train=material()[0]
    net=new(kind,a,i)
    assert raw_weights(net)==cfg["initial"] and count(net)==cfg["budget"]
    opt=learn(net)
    steps=[]
    f=p/"save100.pt"
    for j in range(1,111):
        steps.append(update(train,net,opt,i,j))
        assert steps[-1]["course"]==prior["steps"][j-1]["course"]
        if a=="dense":assert steps[-1]==prior["steps"][j-1]
        if j==100 and not f.exists():
            record=dict(config=signature(cfg),model=net.state_dict(),optimizer=opt.state_dict(),
                        random=torch.get_rng_state(),at=j)
            atomic(f,lambda q:torch.save(record,q))
    store(p/"pre.json",dict(config=signature(cfg),steps=steps,save=digest(f),seconds=monotonic()-t))


def finish(p,cfg,prior):
    if (p/"fit.json").exists():return
    t=monotonic()
    i,kind,a=cfg["seed"],cfg["kind"],cfg["arm"]
    x=read(p/"pre.json")
    f=p/"save100.pt"
    assert x["config"]==signature(cfg)and x["save"]==digest(f)
    s=torch.load(f,weights_only=True,map_location="cpu")
    assert s["config"]==x["config"] and s["at"]==100
    train=material()[0]
    net=new(kind,a,i)
    net.load_state_dict(s["model"])
    opt=learn(net)
    opt.load_state_dict(s["optimizer"])
    torch.set_rng_state(s["random"])
    steps=x["steps"][:100]
    assert raw_weights(net)==steps[-1]["parameters"]
    for j in range(101,STEPS+1):
        steps.append(update(train,net,opt,i,j))
        if j<=110:assert steps[-1]==x["steps"][j-1]
        if a=="dense":assert steps[-1]==prior["steps"][j-1]
    course=signature([v["course"]for v in steps])
    assert course==cfg["practice"]
    fn=p/"parameters.f32"
    if not fn.exists():weights(fn,net)
    assert digest(fn)==steps[-1]["parameters"]==raw_weights(net)
    store(p/"fit.json",dict(config=signature(cfg),pre=digest(p/"pre.json"),steps=steps,
         exact=list(range(101,111)),parameters=digest(fn),seconds=monotonic()-t,course=course))


def encoded(p,cfg):
    v=read(p/"fit.json")
    pre=read(p/"pre.json")
    assert v["config"]==pre["config"]==signature(cfg)
    assert pre["steps"]==v["steps"][:110]and v["pre"]==digest(p/"pre.json")
    assert v["course"]==cfg["practice"]and v["exact"]==list(range(101,111))
    assert v["parameters"]==digest(p/"parameters.f32")and pre["save"]==digest(p/"save100.pt")
    net=new(cfg["kind"],cfg["arm"],cfg["seed"])
    assign(p/"parameters.f32",net)
    assert raw_weights(net)==v["parameters"]==v["steps"][-1]["parameters"]
    if cfg["arm"]=="dense":assert v["parameters"]==cfg["oldmodel"]
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def examine(root,p,cfg,hand,again):
    stage="replay"if again else"exam"
    record=p/(stage+".json")
    t=monotonic()
    net=encoded(p,cfg)
    rows={}
    order=TESTS[::-1]if again else TESTS
    for split,mode in order:
        key=split+"_"+mode
        waves,log=trial(net,hand,mode,split)
        stats,_,pairs=score(mode,log,waves,split)
        proof=stamp(*(waves[k]for k in sorted(waves)))
        assert len(pairs["complete"])==128
        codes={k:"".join("1"if x else"0"for x in seq)for k,seq in pairs.items()}
        if split!="fresh"and cfg["arm"]=="dense":
            f=base.paths(root,cfg["kind"],cfg["seed"],mode,split,"contrast")
            olddoc=read(f)
            assert digest(f)==read(f.parent/"exam.json")["trials"]["contrast_"+key]
            assert olddoc["evidence"]==proof and olddoc["inputs"]==log
        rows[key]=dict(stats=stats,evidence=proof,world=log["scene"],card=signature(log),pairs=codes)
    assert raw_weights(net)==read(p/"fit.json")["parameters"] and raw_weights(hand)==cfg["hand"]
    for k in ("delay","sham","restart"):assert rows["fresh_"+k]["evidence"]==rows["fresh_single"]["evidence"]
    v=dict(config=signature(cfg),fit=digest(p/"fit.json"),results=rows)
    if again:assert v==read(p/"exam.json")["proof"]
    if record.exists():assert read(record)["proof"]==v
    else:store(record,dict(proof=v,seconds=monotonic()-t))


def main(root,i,stage):
    for kind in (KINDS[::-1]if stage=="replay"else KINDS):
        v,hand,prior=validate(root,i,kind)
        if stage=="check":
            check(root,i,kind,v,hand,prior)
            continue
        for a in (ARMS[::-1]if stage=="replay"else ARMS):
            start=monotonic()
            p=site(root,i,kind,a)
            p.mkdir(exist_ok=True,parents=True)
            cfg=dict(**v,arm=a)
            write(p/"config.json",cfg)
            if stage=="pre":begin(p,cfg,prior)
            elif stage=="fit":finish(p,cfg,prior)
            else:examine(root,p,cfg,hand,stage=="replay")
            print("WINGSPAR",i,kind,a,stage,round(monotonic()-start,2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("stage",choices=STAGES)
    args=cli.parse_args()
    assert not sys.flags.optimize
    main(args.root,args.seed,args.stage)
