"""Privileged optical projection check on synthetic known spellings.

This deliberately bypasses the live reader, veto, timing, controller and
environment. Never score a request with this tool.
"""
from pathlib import Path
import argparse
import itertools
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import assembly
import checkpoint as ck
from draft import contacts
from duet import Duet,features,clock,TERMS
import duet_school as school
from paper_window import Pad
from trainer import now
from visit_full import fp
from weave import replay


def lines(group,style):
    form=school.PRACTICE if style=="seen" else school.TRANSFER
    deny=school.BLOCK if style=="seen" else school.DENY
    pairs=school.pairs(group)
    def render(fmt,pair):
        q=school.phrase(fmt,pair)
        return q[:-1]+" now." if style=="suffix" else q
    return ([render(f,p) for f in form for p in pairs],
            [render(f,p) for f in deny for p in pairs],pairs*len(form))


def measure(model,pad,group,style):
    good,block,pairs=lines(group,style)
    x=replay(model,pad,good)
    neg=replay(model,pad,block)
    route,act=model.retina.admit(contacts(x)).unbind(1)
    no=model.retina.admit(contacts(neg))[:,1]
    t=torch.linspace(0.,1.,221)
    z=clock(t[:,None],model.spectrum)
    teacher=torch.tensor(np.stack([school.demos(p,t.double().numpy()) for p in pairs]))
    results=[]
    for cut in (False,True):
        p=z @ model.retina.trace(features(x,cut)).reshape(-1,TERMS,3)
        dist=(p[:,:,:2]-teacher[:,:,:2]).norm(dim=2)
        endpoints=dist[:,[14,78,142,206]].amax(dim=1)
        contact=p[:,:,2]>0.
        events=(contact[:,1:]!=contact[:,:-1]).sum(1)
        correct=(events==4)&~contact[:,0]&~contact[:,-1]
        results.append(dict(group=group,style=style,cut=cut,n=len(good),selected=int((route>=.8).sum()),
            saturating=int((act>=.8).sum()),min_act=float(act.min()),max_act=float(act.max()),
            max_denial=float(no.max()),would_permit=int((no>=.7).sum()),
            mean_error=float(dist.mean()),max_error=float(dist.max()),
            endpoint_good=int((endpoints<=.25).sum()),worst_anchor=float(endpoints.max()),
            pressure_episodes=int(correct.sum()),
            pressure_tick_error=float((contact!=(teacher[:,:,2]>0.)).float().mean())))
    return results


@torch.no_grad()
def run(args):
    school.verify()
    net,d=assembly.load(args.checkpoint,"cpu")
    assert isinstance(net,Duet)
    folder=ck.private(args.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=net.core.seed,checkpoint=args.checkpoint,digest=fp(args.checkpoint),
              at=now(),device="cpu",privileged=True,controls=["cut_last"],os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source()))
    pad=Pad("cpu")
    rows=[]
    for g,s in school.CELLS+school.STRESS:
        a,b=measure(net,pad,g,s)
        rows.extend([a,b])
        print(g,s,a["n"],a["saturating"],a["endpoint_good"],b["endpoint_good"],
              round(a["max_error"],3),a["pressure_episodes"],flush=True)
    ck.record(folder/"projection_audit.json",dict(**meta,rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
