"""Train direct language contacts. The only inputs are packed present and past symbols.

Use --through 110, then --through 200 --resume <.../u000100.pt>
--proof <.../proof.json> with a distinct output directory for a restart test.
"""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

from book_cell import make,count,detached
from book_stream import Edition,train_cost,validate,digest,CODE,GROUPS


def signature(payload):
    return sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()


def atomic(path,save):
    temp=path.with_suffix(".pending")
    if path.exists() or temp.exists():
        raise FileExistsError(path.name)
    save(temp)
    temp.replace(path)


def store(path,record):
    atomic(path,lambda q:q.write_text(json.dumps(record,sort_keys=True,allow_nan=False)+"\n"))


def weights(path,net):
    def write(q):
        with q.open("xb") as f:
            for param in net.parameters():
                param.detach().cpu().numpy().astype("<f4",copy=False).tofile(f)
    atomic(path,write)
    return digest(path)


def assign(path,net):
    if path.stat().st_size!=4*count(net):
        raise ValueError("size of flat parameter file")
    with path.open("rb") as f,torch.no_grad():
        for p in net.parameters():
            a=np.fromfile(f,dtype="<f4",count=p.numel())
            if not np.isfinite(a).all():
                raise ValueError("nonfinite parameter")
            p.copy_(torch.from_numpy(a).reshape_as(p))


def arc(step,total,peak,warm=100):
    if total<=warm:
        raise ValueError("warmup requires a longer horizon")
    return peak*min(1.,step/warm)*(.1+.9*.5*(1+math.cos(math.pi*max(0.,(step-warm)/(total-warm)))))


def trace_tensor(h,x):
    h.update(x.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())


def proof(net,optimizer,state,decisions,losses):
    h=sha256()
    for p in net.parameters():
        trace_tensor(h,p)
        for name,v in sorted(optimizer.state[p].items()):
            h.update(name.encode())
            trace_tensor(h,v)
    for layer in state:
        for x in layer:
            trace_tensor(h,x)
    act=sha256()
    trace_tensor(act,torch.stack(decisions))
    return dict(target_step=110,model_optimizer_state=h.hexdigest(),decisions=act.hexdigest(),
                losses=torch.stack(losses).cpu().tolist(),n=sum(x.numel() for x in decisions))


def setup(device,seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if device=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        if not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 required")


def fit(args):
    out=args.out
    if args.through>args.target or args.through<1 or args.target<=100:
        raise ValueError("invalid training horizon")
    if args.length%16 or args.length<16 or args.copies<1:
        raise ValueError("invalid block")
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    device=args.device
    cuda=device=="cuda"
    setup(device,args.seed)
    if args.kind in ("scrapbook","mingle") and not args.scrap:
        raise ValueError("page training required")
    paper=args.kind in ("silt","reed","slate","quartz")
    if args.pad!=(args.kind in ("pad","scrapbook","mingle") or paper):
        raise ValueError("optical contacts and lessons must agree")
    data=Edition(args.data,device,args.seed,tuple(int(n) for n in args.parts.split(",")),args.copies,mix=args.mix,prose=args.prose,course=args.course,
                 switch=args.switch,practise=args.practise,pad=args.pad,chronicle=args.chronicle,bookmark=args.bookmark,weave=args.weave,facing=args.facing,cast=args.cast,ballad=args.ballad,duet=args.duet,scrap=args.scrap,paths=args.paths,dispatch=args.dispatch,rival=bool(args.rival),lantern=args.lantern,moor=args.moor,bindery=args.bindery)
    net=make(args.kind,args.size,fast=cuda).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=args.peak,betas=(.9,.95),weight_decay=.08,
                          fused=cuda)
    config=dict(seed=args.seed,kind=args.kind,size=args.size,count=count(net),device=device,
                precision="bf16" if cuda else "fp32",data=data.mark,parts=args.parts,
                alphabet=data.alphabet,batch=16*args.copies,length=args.length,
                peak=args.peak,target=args.target,optimizer="AdamW(.9,.95,.08)",clip=1.,
                origin=args.origin,stop=args.stop,interval=args.interval,code={v:digest(Path(__file__).with_name(v)) for v in
                ("book_cell.py","book_scan.py","book_train.py","book_stream.py","book_control.py","book_residual.py")})
    if args.lantern:
        if not args.brief or not args.answers or args.kind not in ("glint","haze","cadenza") or args.cord:
            raise ValueError("LANTERN comparison")
        config.update(lantern=True)
    if args.moor!=(args.kind in ("skiff","hull","moor")):
        raise ValueError("use one prospective memory condition")
    if args.moor:
        if not args.brief or not args.answers or args.cord or args.length!=256 or args.copies!=1:
            raise ValueError("MOOR comparison")
        config.update(moor=True)
        config["code"]["book_moor.py"]=digest(Path(__file__).with_name("book_moor.py"))
    if args.kind in ("glint","haze","skiff","hull","moor"):
        for f in ("book_glint.py","book_pledge.py","book_affix.py","book_rivet.py","book_cadenza.py"):
            config["code"][f]=digest(Path(__file__).with_name(f))
    if paper:
        if not (args.dispatch and args.pad and args.bookmark and args.scrap and args.answers and args.brief):
            raise ValueError("SLATE comparison requires optical contact training")
        config.update(slate=True)
        for f in ("book_slate.py","book_glint.py","book_pledge.py","book_affix.py","book_duet.py",
                  "book_rivet.py","book_cadenza.py"):
            config["code"][f]=digest(Path(__file__).with_name(f))
    if args.rival:
        if not args.answers or not args.brief or args.cord or args.kind!="rivet" or args.length!=256 or args.copies!=1:
            raise ValueError("RIVAL compares identical fixed RIVET streams")
        config.update(rival=args.rival)
    if args.dispatch:
        config.update(dispatch=True)
    if args.bindery:
        if args.kind!="quartz" or args.length!=256 or args.copies!=1:
            raise ValueError("BINDERY requires the matched QUARTZ model")
        config.update(bindery=True)
    if args.paths:
        config.update(paths=True)
    if args.kind in ("crossbar","parallel"):
        for f in ("book_pledge.py","book_crossbar.py"):
            config["code"][f]=digest(Path(__file__).with_name(f))
    if args.kind in ("bind","pool"):
        for f in ("book_pledge.py","book_bind.py"):
            config["code"][f]=digest(Path(__file__).with_name(f))
    if args.kind in ("stanza","cadenza"):
        config["code"]["book_cadenza.py"]=digest(Path(__file__).with_name("book_cadenza.py"))
    if args.kind in ("duet","chorus","scrapbook","mingle"):
        config["code"]["book_duet.py"]=digest(Path(__file__).with_name("book_duet.py"))
    if args.kind in ("rivet","drain","stanza","cadenza","duet","chorus","scrapbook","mingle"):
        for f in ("book_pledge.py","book_affix.py","book_rivet.py"):
            config["code"][f]=digest(Path(__file__).with_name(f))
    if args.kind in ("affix","misfold"):
        config["code"]["book_affix.py"]=digest(Path(__file__).with_name("book_affix.py"))
    if args.kind in ("pin","mute","affix","misfold"):
        config["code"]["book_pin.py"]=digest(Path(__file__).with_name("book_pin.py"))
    if args.kind in ("pledge","echocharge"):
        config["code"]["book_pledge.py"]=digest(Path(__file__).with_name("book_pledge.py"))
    if args.pad:
        config.update(pad=True,shares=data.shares)
        config["code"]["book_pad.py"]=digest(Path(__file__).with_name("book_pad.py"))
    if args.bookmark:
        if not args.pad or not args.answers:
            raise ValueError("read-only observed letters require masked practice")
        config.update(bookmark=True)
    if args.facing:
        config.update(facing=True)
    if args.scrap:
        config.update(scrap=True,warm=250,monitored=GROUPS)
        if args.kind!="pad":
            config["code"]["book_scrap.py"]=digest(Path(__file__).with_name("book_scrap.py"))
    if args.brief:
        config["brief"]=True
    if args.mix:
        config["mix"]=True
    if args.course:
        config.update(course=True,shares=data.shares)
    if args.switch:
        config.update(switch=True,practise=args.practise,shares=data.shares)
    if args.chronicle:
        config.update(chronicle=True,shares=data.shares,warm=250,monitored=GROUPS)
    if args.cast:
        config.update(cast=True)
    if args.weave:
        config.update(weave=True,shares=data.shares,warm=250,monitored=GROUPS)
    if args.duet:
        config.update(duet=True)
    if args.ballad:
        config.update(ballad=True)
    if args.answers:
        config.update(answers=True)
    warm=250 if args.prose or args.chronicle or args.weave or args.scrap else 100
    observed=GROUPS[:2] if args.prose else GROUPS
    if args.prose:
        config.update(prose=True,warm=warm,shares=data.shares,monitored=observed)
    if args.cord:
        import book_cord
        book_cord.validate(args,data)
        lanes=book_cord.groups(device)
        config.update(cord=args.cord,batch=4,streams=16,segment=book_cord.BLOCK)
        config["code"]["book_cord.py"]=digest(Path(__file__).with_name("book_cord.py"))
    if args.spine:
        import book_spine
        labels=book_spine.Labels(args,data)
        config.update(spine=args.spine,marks=book_spine.MARK)
        config["code"]["book_spine.py"]=digest(Path(__file__).with_name("book_spine.py"))
    mark=signature(config)
    store(out/"plan.json",dict(config=config,hash=mark,through=args.through))
    if args.resume:
        # Only for this host's own optimizer checkpoints. Do not accept an
        # arbitrary checkpoint or execute contents received from another host.
        state=torch.load(args.resume,weights_only=True,map_location="cpu")
        if state["hash"]!=mark:
            raise ValueError("checkpoint configuration")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        prev=tuple(tuple(s.to(device) for s in pair) for pair in state["live"])
        processed=int(state["step"])
        best=state["best"]
        unimproved=state["unimproved"]
        torch.set_rng_state(state["cpu_rng"])
        if cuda:
            torch.cuda.set_rng_state(state["gpu_rng"])
        del state
    else:
        if args.origin:
            if not args.initial or digest(args.initial)!=args.origin:
                raise ValueError("requires matched predecessor")
            if args.kind in ("pin","mute","affix","misfold","pad","pledge","echocharge","rivet","drain","bind","pool","stanza","cadenza","duet","chorus","scrapbook","mingle","crossbar","parallel","glint","haze","skiff","hull","moor","silt","reed","slate","quartz") and args.initial.stat().st_size!=4*count(net):
                if paper:
                    from book_slate import transplant
                elif args.moor:
                    from book_moor import transplant
                elif args.kind in ("glint","haze"):
                    from book_glint import transplant
                elif args.kind in ("crossbar","parallel"):
                    from book_crossbar import transplant
                elif args.kind in ("scrapbook","mingle"):
                    from book_scrap import transplant
                elif args.pad:
                    from book_pad import transplant
                elif args.kind in ("duet","chorus"):
                    from book_duet import transplant
                elif args.kind in ("stanza","cadenza"):
                    from book_cadenza import transplant
                elif args.kind in ("bind","pool"):
                    from book_bind import transplant
                elif args.kind in ("rivet","drain"):
                    from book_rivet import transplant
                elif args.kind in ("pledge","echocharge"):
                    from book_pledge import transplant
                else:
                    from book_pin import transplant
                prior=make("rail",args.size,fast=cuda)
                assign(args.initial,prior)
                transplant(net,prior)
                del prior
            else:
                assign(args.initial,net)
        elif args.initial:
            raise ValueError("missing predecessor digest")
        prev=net.initial(config.get("streams",config["batch"]))
        processed=0
        best=1.e8
        unimproved=0
    first=processed
    if first>=args.through or args.proof and first!=100:
        raise ValueError("bad continuation")
    def emit(kind,**data):
        record=dict(kind=kind,step=processed,since=time.perf_counter()-start,**data)
        with (out/"progress.jsonl").open("a",encoding="utf8") as handle:
            handle.write(json.dumps(record,sort_keys=True,allow_nan=False)+"\n")
        print(kind,processed,round(record["since"],3),flush=True)
    def save():
        dest=out/f"u{processed:06d}.pt"
        item=dict(model=net.state_dict(),opt=opt.state_dict(),hash=mark,step=processed,
                  best=best,unimproved=unimproved,
                  live=prev,cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state() if cuda else None)
        atomic(dest,lambda p:torch.save(item,p))
        emit("checkpoint",sha256=digest(dest))
    def amp():
        return torch.autocast("cuda",dtype=torch.bfloat16) if cuda else nullcontext()
    def score():
        nonlocal best,unimproved
        dev=validate(net,data,amp)
        primary=math.exp(sum(math.log(dev[k]["answer"]["bpb"]) for k in observed)/len(observed))
        if processed%args.interval==0:
            if primary<.999*best:
                best=primary
                unimproved=0
            else:
                unimproved+=1
        emit("held",dev=dev,primary=primary,best=best,unimproved=unimproved)
    def sync():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()
    emit("start",hash=mark,number=count(net),torch=str(torch.__version__))
    if first==0:
        score()
    stats=[]
    choices=[]
    proof_loss=[]
    tokens=config["batch"]*args.length
    spent=0.
    measured=0
    then=sync()
    for step in range(first+1,args.through+1):
        lr=arc(step,args.target,args.peak,warm)
        opt.param_groups[0]["lr"]=lr
        if args.cord:
            pair,early,lane=book_cord.schedule(data,lanes,step-1)
        elif args.brief:
            pair,early=data.brief_batch(step-1,args.length)
        else:
            pair,early=data.batch(step-1,args.length),None
        opt.zero_grad(set_to_none=True)
        with amp():
            if args.cord:
                output,next_state=book_cord.train(net,(pair[:,:-1]&CODE).long(),prev,lane,args.cord)
            elif args.spine:
                output,next_state,light=net.observe((pair[:,:-1]&CODE).long(),prev)
            elif args.pad:
                output,next_state=net.practice(pair[:,:-1],prev)
            else:
                output,next_state=net((pair[:,:-1]&CODE).long(),prev)
        tags=data.competitors(step-1,args.length) if args.rival else None
        loss=train_cost(output,pair[:,1:],early,args.answers,args.pad,tags,args.rival)
        if args.spine:
            ann=labels.batch(step-1,args.length)
            loss=loss+book_spine.extra(args.spine,net,output,light,pair[:,1:],ann)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        prev=detached(next_state)
        stats.append(torch.stack((loss.detach(),grad.detach())))
        if 100<step<=110:
            choices.append(output.detach().argmax(-1))
            proof_loss.append(loss.detach())
        processed=step
        held=step%args.interval==0 or step in (100,200) or step==args.through
        writing=step==100 or step%args.save==0 or step==args.through
        if step%50==0 or held or writing or step==110 or step==1:
            total=sync()-then
            measured+=len(stats)
            spent+=total
            ar=torch.stack(stats).cpu().numpy()
            if not np.isfinite(ar).all():
                raise ValueError("nonfinite gradient")
            emit("train",loss=float(ar[:,0].mean()),grad=float(ar[:,1].mean()),
                 maximum=float(ar[:,1].max()),seconds=total,rate=len(stats)*tokens/total,
                 n=len(stats),lr=lr)
            stats.clear()
            if step==110 and first<=100:
                p=proof(net,opt,prev,choices,proof_loss)
                store(out/"proof.json",p)
                if args.proof and p!=json.loads(args.proof.read_text()):
                    raise ValueError("diverged on restart")
                emit("restart",exact=bool(args.proof),decisions=p["n"])
            if held:
                score()
            halted=(args.stop>0 and unimproved>=args.stop)
            if writing or halted:
                save()
            if halted:
                emit("plateau",unimproved=unimproved)
                break
            then=sync()
    assert measured==processed-first
    comparison={}
    if args.prose:
        comparison["common"]=validate(net,data,amp,limit=16384)
    sha=weights(out/"parameters.f32",net)
    emit("finished",first=first,through=processed,charged_tokens=tokens*measured,
         rate=tokens*measured/spent,sha256=sha,
         peak_memory=torch.cuda.max_memory_allocated() if cuda else 0,**comparison)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=["cpu","cuda"],required=True)
    p.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    p.add_argument("--size",default="small")
    p.add_argument("--kind",default="rail")
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--parts",default="1,1,1")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--through",type=int,required=True)
    p.add_argument("--length",type=int,default=256)
    p.add_argument("--copies",type=int,default=1)
    p.add_argument("--peak",type=float,default=.002)
    p.add_argument("--target",type=int,default=2000)
    p.add_argument("--save",type=int,default=1000)
    p.add_argument("--interval",type=int,default=250)
    p.add_argument("--stop",type=int,default=0)
    p.add_argument("--resume",type=Path)
    p.add_argument("--proof",type=Path)
    p.add_argument("--brief",action="store_true")
    p.add_argument("--mix",action="store_true")
    p.add_argument("--prose",action="store_true")
    p.add_argument("--course",action="store_true")
    p.add_argument("--bookmark",action="store_true")
    p.add_argument("--chronicle",action="store_true")
    p.add_argument("--cast",action="store_true")
    p.add_argument("--duet",action="store_true")
    p.add_argument("--scrap",action="store_true")
    p.add_argument("--paths",action="store_true")
    p.add_argument("--lantern",action="store_true")
    p.add_argument("--moor",action="store_true")
    p.add_argument("--spine",choices=("fleck","spine"))
    p.add_argument("--rival",choices=("anvil","wick","rival"))
    p.add_argument("--dispatch",action="store_true")
    p.add_argument("--bindery",action="store_true")
    p.add_argument("--ballad",action="store_true")
    p.add_argument("--cord",choices=("short","through"))
    p.add_argument("--facing",action="store_true")
    p.add_argument("--weave",action="store_true")
    p.add_argument("--pad",action="store_true")
    p.add_argument("--switch",action="store_true")
    p.add_argument("--practise",action="store_true")
    p.add_argument("--answers",action="store_true")
    p.add_argument("--origin",default="")
    p.add_argument("--initial",type=Path)
    return p


if __name__=="__main__":
    fit(parser().parse_args())
