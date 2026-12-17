"""V2D. Test relative peak selection against an extra opponent measurement."""
import os
import argparse
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from sensor import Retina
import contract as io
import checkpoint as ck
from move_fit import loaded
from evaluate import run_policy,tally,fingerprint
import world


def rival(v,old):
    d=(v.peaks[:,:,:2]-v.peaks[:,:1,:2]).abs().amax(-1)
    tone=(v.peaks[:,:,3]-v.peaks[:,:,5]).abs()
    new=(tone*(d>12.)).amax(-1)/.008
    return torch.maximum(old,new.clamp_max(1.))


class PairEye(Retina):
    def sample(self,obs,prev):
        p,v=super().sample(obs,prev)
        plus=rival(v,p.optical[:,23])
        optical=torch.cat((p.optical[:,:23],plus[:,None],p.optical[:,24:]),1)
        return p._replace(optical=optical),v


def pair(seed,n,device):
    s=world.make(seed,[world.TWIN]*n,device,"dev")
    xy=s.target[:,1]
    row=torch.arange(128,device=device)
    mask=(row[None,:,None]-xy[:,None,:]).abs()<=.5*(s.width[:,None,None]-1.)
    erase=mask[:,:,0][:,None,:]&mask[:,:,1][:,:,None]
    light=s.light.clone()
    light[:,1]=torch.where(erase[:,None],s.light[:,0],s.light[:,1])
    return s,s._replace(light=light,kind=torch.full_like(s.kind,world.COLD))


@torch.no_grad()
def main(args):
    net,d=loaded(args.checkpoint,args.device)
    out=ck.private(args.name)
    out.mkdir(exist_ok=False)
    records={x:[] for x in ("two","one")}
    identity=[]
    for i in range(8):
        scenes=pair(885103+i*10,128,args.device)
        for key,scene in zip(records,scenes):
            identity.append(fingerprint(scene))
            obs=world.picture(scene,torch.zeros_like(scene.kind),io.rest(scene.start))
            p,v=net.retina.sample(obs,net.retina.start(128))
            r=p.optical[:,23]
            b=rival(v,r)
            records[key].extend(torch.stack((r,b),1).cpu().tolist())
    scores={}
    for key,vals in records.items():
        z=torch.tensor(vals)
        scores[key]={mode:tally(((z[:,i]>=.55)==(key=="two")).tolist())
                     for i,mode in enumerate(("relative","absolute"))}
    for arm in ("relative","absolute"):
        if arm=="absolute":
            retina=PairEye()
            retina.load_state_dict(net.retina.state_dict())
            net.retina=retina.to(args.device)
        for key,scene in zip(records,pair(885103,128,args.device)):
            trace=run_policy(net,scene,"learned",steps=100)
            target=scene.target[:,0].cpu()
            distance=(trace.cursor-target[:,None]).norm(dim=-1)
            hit=(distance<=1.5).any(1)
            still=~trace.move.any(1)
            clean=~(trace.presses.any(2)|trace.keys.bool()|trace.wheels.bool()).any(1)
            passed=clean&(still if key=="two" else hit)
            scores[key]["motion_"+arm]=tally(passed.tolist())
    report=dict(seed=d["config"]["seed"],parent=ck.reference(ck.locate(args.checkpoint)),
                scenes=identity,scores=scores,values=records,sources=ck.source())
    ck.record(out/"pairs.json",report)
    print(scores)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",required=True)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--device",default="cuda")
    main(parser.parse_args())
