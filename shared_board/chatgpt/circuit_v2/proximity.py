"""V2BV. Change the distance response of a single pressure contact."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joint
import torch
import checkpoint as ck
from actuator import ToolEye
import action_eval
import assembly


class Wide(ToolEye):
    def sample(self,obs,prev):
        p,v=super().sample(obs,prev)
        rr=(obs.cursor-v.centre).square().sum(-1,keepdim=True)
        proximity=torch.exp(-rr/8.)
        filtered=.65*prev.activity[:,2:3]+.35*proximity
        patch=p.local[:,5,0].flatten(1)
        gain=((patch-patch.mean(1,keepdim=True)).abs().amax(1,keepdim=True)*3.4).clamp_max(1.)
        change=p.optical.clone()
        change[:,130:131]=gain*proximity
        change[:,136:137]=gain*filtered
        activity=torch.cat((v.activity[:,:2],filtered,v.activity[:,3:]),1)
        return p._replace(optical=change),v._replace(activity=activity)


if __name__=="__main__":
    c=argparse.ArgumentParser()
    c.add_argument("--name",required=True)
    c.add_argument("--checkpoint",required=True)
    c.add_argument("--device",default="cuda")
    a=c.parse_args()
    net,d=assembly.load(a.checkpoint,"cpu")
    assert type(net.retina) is ToolEye
    net=joint.extra(net,Wide).eval().to(a.device)
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    ck.record(out/"settings.json",dict(parent=ck.reference(ck.locate(a.checkpoint)),sources=ck.source()))
    action_eval.panel(net,a.device,out/"panel_short.json")
    action_eval.panel(net,a.device,out/"panel_full.json",full=True,new=True)
