"""One saved model, independently started diagnostic histories.

This never installs an OS hook. Even ghost mode uses synthetic frames.
"""
import argparse
import sys
from pathlib import Path
import os

sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
import checkpoint as ck
import assembly
from actuator import ToolEye
from rival_probe import rival
import checks
import interleave
import visits
import action_eval
import evaluate
import streams
import physical
import world
import contract as io


class CrowdEye(ToolEye):
    """The same V2D optical measurement at both contact points."""
    def sample(self,obs,prev):
        p,v=super().sample(obs,prev)
        a=23
        b=32+64+23
        old=p.optical
        new=rival(v,old[:,a])
        patch=p.local[:,5,0].flatten(1)
        gain=((patch-patch.mean(1,keepdim=True)).abs().amax(1,keepdim=True)*3.4).clamp_max(1.)
        replacement=torch.cat((old[:,:a],new[:,None],old[:,a+1:b],
                         new[:,None]*gain,old[:,b+1:]),1)
        return p._replace(optical=replacement),v


def extra(net,cls):
    eye=cls()
    eye.load_state_dict(net.retina.state_dict(),strict=True)
    net.retina=eye
    return net


def ghost(net,device,out,ticks=128):
    scene=world.make(721703,[0,1,2,3,4,5,6],device,"dev")
    tr=evaluate.run_policy(net,scene,"learned",steps=ticks)
    ck.record(out/"ghost.json",dict(source="synthetic",os_input=False,
              start=scene.start.tolist(),frames={n:v.tolist() for n,v in zip(tr._fields,tr)}))


def hand(net,device,out,alternate,modes):
    aggregate={}
    for mode in modes:
        aggregate[mode]=[]
        for theme in range(2):
            dst=out/f"{mode}_{theme}.json"
            z=streams.continuous(net,device,theme,mode,dst,150000 if alternate else 0)
            aggregate[mode].append(z["summary"])
    ck.record(out/"digest.json",aggregate)


def old(net,device,method,folder,options):
    z={**options,"hold":True,"impedance":True,"arm":method}
    seed=options["seed"]
    interleave.LiveArm.gap=options["gap"]
    if method=="short":
        z["isolated"]=checks.retention(net.cpu(),seed)
        z["live"]=interleave.active(net,seed)
        print("dialogue",z["live"],flush=True)
    elif method=="delay":
        z["delay"]=interleave.delay(net,seed,10000,device)
        print("delay",{k:v for k,v in z["delay"].items() if k!="rows"},flush=True)
    else:
        assert method=="full"
        z["bench"]=interleave.full(net.cpu(),seed,device,False)
    ck.record(folder/"retention.json",z)


def main(args):
    net,d=assembly.load(args.checkpoint,"cpu")
    if args.rival:
        assert type(net.retina) is ToolEye
        extra(net,CrowdEye)
    if args.disconnect:
        assert hasattr(net,"disconnect")
        net.disconnect=True
    out=ck.private(args.name)
    out.mkdir(exist_ok=False)
    dev=args.device
    info=dict(seed=net.core.seed,sources=ck.source(),checkpoint=ck.reference(ck.locate(args.checkpoint)),
              stage=d["config"]["stage"],architecture=type(net).__name__,sensor=type(net.retina).__name__,
              gap=args.gap,rival=args.rival,disconnect=args.disconnect,device=dev,tasks=args.tests,
              os_input=False)
    ck.record(out/"settings.json",info)
    if len(set(args.tests)&{"short","delay","full"})>1:
        raise ValueError("Use a separate run name for each legacy examiner.")
    if ("buttons" in args.tests)+("all_buttons" in args.tests)+("panel" in args.tests)>1:
        raise ValueError("Choose a single panel per folder.")
    for name in args.tests:
        net.to(dev).eval()
        if name in ("short","delay","full"):
            old(net,dev,name,out,info)
        elif name=="visits":
            x=visits.run(net,dev,args.scene)
            ck.record(out/"visits.json",dict(**info,scene=args.scene,ground=True,**x))
            print("visits",x["summary"],flush=True)
        elif name=="integer":
            physical.panel(net,dev,out/"integer.json")
        elif name in ("buttons","all_buttons"):
            action_eval.panel(net,dev,out/"panel.json",full=name=="all_buttons",
                              new=args.fresh,shuffle=args.shuffle)
        elif name=="panel":
            evaluate.panel_test(net,net.core.seed,out/"panel.json",dev,args.stress,args.fresh)
        elif name=="streams":
            hand(net,dev,out,args.fresh,args.modes)
        elif name=="ghost":
            ghost(net,dev,out)
        else:
            raise ValueError(name)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--tests",nargs="+",required=True,
                   choices=("short","delay","full","visits","buttons","all_buttons","panel","ghost","integer","streams"))
    p.add_argument("--modes",nargs="+",choices=("learned","offset","noise","fixed","teacher","cut"),default=["learned"])
    p.add_argument("--scene",type=int,default=870037)
    p.add_argument("--gap",type=int,default=1)
    p.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    p.add_argument("--rival",action="store_true")
    p.add_argument("--disconnect",action="store_true")
    p.add_argument("--shuffle",action="store_true")
    p.add_argument("--stress",action="store_true")
    p.add_argument("--fresh",action="store_true")
    main(p.parse_args())
