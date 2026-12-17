"""Do old answers and device silence survive actual combined transitions?"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")

import torch

import checks
import contract as io
import checkpoint as ck
from companion import Circuit
from core import Charge
import release
import runtime
from clocked import Clocked,sample
import world

QA=[("My dog's name is Rex.","What is my dog's name?"),
    ("I live in Tamworth.","Where do I live?"),
    ("My favourite colour is blue.","What is my favourite colour?"),
    ("The ball is under the left cup.","Where is the ball?")]


def transform(x,fn):
    if torch.is_tensor(x):
        return fn(x)
    return type(x)(*(transform(v,fn) for v in x))


class LiveArm:
    """Examiner supplies release characters on the valid legacy port.
    The same model sees a live rendered empty canvas and all its actual
    device proposals are executed in the virtual world at every step.
    """
    dev="cpu"
    gap=0

    def __init__(self,net,seed=701101,kind=world.EMPTY):
        self.net=net
        self.scene=world.make(seed,[kind],"cpu","dev")
        self.ticks=0
        self.raw=0
        self.moves=0
        self.start=runtime.first(net,self.scene)

    def run(self,x,ctx):
        scores=[]
        for token in x.unbind(1):
            for _ in range(self.gap):
                screen=world.picture(self.scene,ctx.tick,ctx.body)
                y,state,p=self.net.tick(screen,ctx.live)
                cmd=io.propose(y,ctx.body)
                self.ticks+=1
                self.raw+=int(bool(cmd.buttons.any() or cmd.wheel.any() or cmd.keys.any()))
                self.moves+=int(cmd.move.item())
                ctx=runtime.Context(state,io.apply(ctx.body,cmd),ctx.teacher,ctx.tick+1)
            text=token[:,None]
            screen=world.picture(self.scene,ctx.tick,ctx.body)
            y,state,p=self.net.tick(screen,ctx.live,text,torch.ones_like(text,dtype=torch.bool))
            cmd=io.propose(y,ctx.body)
            body=io.apply(ctx.body,cmd)
            self.ticks+=1
            self.raw+=int(bool(cmd.buttons.any() or cmd.wheel.any() or cmd.keys.any()))
            self.moves+=int(cmd.move.item())
            scores.append(y.text)
            ctx=runtime.Context(state,body,ctx.teacher,ctx.tick+1)
        return torch.stack(scores,1),ctx


@torch.no_grad()
def active(net,seed):
    legacy=release.legacy()
    ref=json.loads((release.HOME/"release.json").read_text())["fixtures"][seed-1]
    arm=LiveArm(net)
    answers,ctx=legacy.say_on(arm,ref["questions"],arm.start)
    gaps=[i for i,(x,y) in enumerate(zip(answers,ref["answers"])) if x!=y]
    return dict(same=len(answers)-len(gaps),correct=sum(x==y for x,y in zip(answers,ref["wanted"])),
                answers=answers,disagree=gaps,raw=arm.raw,moves=arm.moves,ticks=arm.ticks)


@torch.no_grad()
def delay(net,seed,steps,device,graph=True):
    legacy=release.legacy()
    before=[]
    expected=[]
    net.cpu()
    neutral=checks.Rehearse(net)
    for line,query in QA:
        _,q=legacy.say_on(neutral,[line],net.initial(1).charges)
        want=legacy.say_on(neutral,[query],q)[0][0]
        expected.append(want)
        before.append(q)
    # Four fresh neutral, four very stale, four independent reaches and
    # four independent neutral empty rest starts. Query each fact.
    q=Charge(*(torch.cat(seq).repeat(4,1).to(device) for seq in zip(*before)))
    net.to(device)
    scene=world.make(760071,[world.EMPTY]*8+[world.COLD]*4+[world.EMPTY]*4,device,"dev")
    scene.every[4:8]=steps+1
    ctx=runtime.first(net,scene)
    q=Charge(*(torch.cat((x[:12],y[12:]),0) for x,y in zip(q,ctx.live.charges)))
    ctx=ctx._replace(live=ctx.live._replace(charges=q))
    if isinstance(net,Clocked):
        ctx=ctx._replace(live=ctx.live._replace(contact=sample(q)))
    runner=runtime.Runner(net,scene,"learned",graph=graph)
    runner.setup(scene,ctx)
    violations=torch.zeros(16,device=device)
    moves=torch.zeros_like(violations)
    examples=[]
    max_drift=torch.zeros((),device=device)
    for i in range(0,steps,250):
        tr=runner.collect(min(250,steps-i),False)
        violations+=((tr.presses>0).any(-1)|(tr.keys!=0)|(tr.wheels!=0)).sum(1)
        moves+=tr.move.sum(1)
        end=runner.ctx.live.charges
        for k in ("lkey","links","v1","v_in"):
            max_drift=torch.maximum(max_drift,(getattr(q,k)-getattr(end,k)).abs().max())
        if i==0:
            examples=[dict(ticks=min(250,steps),moves=moves.int().tolist())]
    end=transform(runner.ctx,lambda x:x.cpu().clone())
    del runner
    net.cpu()
    rows=[]
    for i in range(12):
        subset=transform(end,lambda x:x[i:i+1])
        query=QA[i%4][1]
        a=legacy.say_on(neutral,[query],subset.live.charges)[0][0]
        arm=LiveArm(net,seed=701201+i)
        b=legacy.say_on(arm,[query],subset)[0][0]
        rows.append(dict(mode=("quiet","paused","reach")[i//4],case=i%4,
                         immediate=expected[i%4],neutral=a,live=b,
                         live_same=b==expected[i%4],neutral_same=a==expected[i%4],
                         query_moves=arm.moves,query_events=arm.raw))
    return dict(ticks=steps,drift=float(max_drift),early=examples,
         proposals=violations.int().tolist(),moves=moves.int().tolist(),
         agreement=[sum(r["live_same"] for r in rows if r["mode"]==typ) for typ in ("quiet","paused","reach")],
         neutral=[sum(r["neutral_same"] for r in rows if r["mode"]==typ) for typ in ("quiet","paused","reach")],
         rows=rows)


class BenchArm:
    """Original next-character exam. Teacher-forced, no device credit."""
    def __init__(self,net,device,drive=False):
        self.net=net
        self.dev=device
        self.drive=drive

    def start(self,n):
        q=self.net.initial(n)
        if self.drive:
            screen=transform(checks.plain(n),lambda x:x.to(self.dev))
            packet,_=self.net.retina.sample(screen,q.retina)
            self.p=self.net.retina.project_packet(packet)[:,None].expand(-1,256,-1)
        return q.charges

    def run(self,x,st):
        s=self.p[:,:x.shape[1]] if self.drive else st.v4.new_zeros(*x.shape,160)
        q,lg,top=self.net.core(s,st,x,torch.ones_like(x,dtype=torch.bool))
        return lg,q


@torch.no_grad()
def full(net,seed,dev,drive=False):
    old=release.legacy()
    ref=json.loads((release.BENCH/f"results/circuit_v1/run3/CFB_s{seed}.json").read_text())
    arm=BenchArm(net.to(dev),dev,drive)
    out={}
    for mode,turns in (("fresh",old.dw.PRACTICE_TURNS),("long",old.dw.LONG_TURNS)):
        # Fixed 64 x 32,000 per release exam. The old scorer supplies
        # exactly its normal test corpus and aggregates.
        start=time.perf_counter()
        result=old.v1.bench(arm,turns)
        gaps={}
        def recurse(a,b,prefix):
            for k,v in a.items():
                if k not in b or k.startswith("n_") or k=="bits":
                    continue
                if isinstance(v,dict):
                    recurse(v,b[k],prefix+k+"/")
                elif type(v) in (int,float) and type(b[k]) in (int,float):
                    gaps[prefix+k]=round(v-b[k],4)
        recurse(result,ref[mode],"")
        out[mode]=dict(measured=result,release=ref[mode],difference=gaps,
                       elapsed=time.perf_counter()-start,minimum=min(gaps.values()))
        print(mode,result["told"],result["untold"],result["draw"]["outright_new"],min(gaps.values()),flush=True)
    return out


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint")
    cli.add_argument("--impedance",action="store_true")
    cli.add_argument("--hold",action="store_true")
    cli.add_argument("--gap",type=int,default=0)
    cli.add_argument("--seed",type=int,default=1)
    cli.add_argument("--name",required=True)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--ticks",type=int,default=10000)
    cli.add_argument("--arm",choices=("short","delay","full","drive"),default="short")
    args=cli.parse_args()
    d=ck.read(args.checkpoint) if args.checkpoint else None
    seed=d["config"]["seed"] if d else args.seed
    ck.initialise(seed)
    out=ck.private(args.name)
    out.mkdir(exist_ok=False,parents=True)
    net=(Clocked if args.hold else Circuit)(seed).eval()
    if d:
        net.load_state_dict(d["model"])
        net.core.refresh()
    if args.impedance and not args.hold:
        import strobes
        strobes.isolate(net)
    LiveArm.gap=args.gap
    data=dict(seed=seed,arm=args.arm,impedance=args.impedance or args.hold,hold=args.hold,gap=args.gap,checkpoint=ck.reference(ck.locate(args.checkpoint)) if d else None,
              sources=ck.source())
    if args.arm=="short":
        data["isolated"]=checks.retention(net,seed)
        data["live"]=active(net,seed)
        print(data["isolated"]["same"],data["live"]["same"],data["live"]["moves"],data["live"]["ticks"],flush=True)
    elif args.arm=="delay":
        data["delay"]=delay(net,seed,args.ticks,args.device)
        print({k:v for k,v in data["delay"].items() if k!="rows"},flush=True)
    else:
        data["bench"]=full(net,seed,args.device,args.arm=="drive")
    ck.record(out/"retention.json",data)


if __name__=="__main__":
    main()
