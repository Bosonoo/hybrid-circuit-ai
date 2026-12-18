"""Separate locating, confirming focus and reading on identical pages.

The examiner supplies the correct aperture in this measurement only. The
integrated three-turn trial instead has to find every window unaided.
"""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import hashlib
import torch
import torch.nn.functional as F
import assembly
import checkpoint as ck
import contract as io
from focal import Focal,optical,nominal
from focal_lab import MEASURE,response
from pane_field import THRESHOLD
from phase_field import Neighbour
import paper_window as w
from read_reply import conversation
from trainer import now


CONDITIONS=((16,"nearest"),(20,"nearest"),(24,"nearest"),(20,"bilinear"),
            (24,"bilinear"),(20,"bicubic"),(24,"bicubic"))
N=64


def show(face,k,method):
    if k==16:
        rendered=face[:,None]
    else:
        rendered=F.interpolate(face[:,None],size=(8*k,8*k),mode=method,
                   align_corners=None if method=="nearest" else False).clamp(0.,1.)
    tile=rendered[:,:,:k,k:k*2]
    size=192-k*8
    full=F.pad(rendered,(0,size,0,size),mode="replicate").expand(-1,3,-1,-1)
    return full,tile


def evidence(net,rendered,expected):
    n=len(rendered)
    levels=[]
    for j in range(0,n,8):
        frame=rendered[j:j+8]
        st=net.initial(len(frame))
        cursor=frame.new_tensor([[76.,124.]]).repeat(len(frame),1)
        body=io.rest(cursor)
        obs=io.Observation(frame,cursor,body.displacement,body.buttons,body.keys,
                  torch.full((len(frame),),.02),torch.zeros(len(frame)),torch.ones(len(frame),dtype=torch.bool))
        out,live,packet=net.tick(obs,st)
        cmd=io.propose(out,body)
        device=cmd.move|cmd.buttons.bool().any(1)|cmd.keys.bool().any(1)|(cmd.wheel!=0)
        optical=packet.optical[:,-12:]
        page,here,read,symbol=optical[:,:4].unbind(1)
        alignment=optical[:,10]
        right=(read>.5)&(symbol==expected)
        levels.append(torch.stack((page,here,read,right,device,alignment,symbol),1))
    return torch.cat(levels)


def score(values,peak,error,drive):
    def part(z):
        page,here,read,correct,events,alignment,symbol=z.unbind(1)
        return dict(n=len(z),seen=int(page.sum()),focus=int(here.sum()),read=int(read.sum()),
              correct=int(correct.sum()),events=int(events.sum()),mean=float(alignment.mean()),
              min=float(alignment.min()),max=float(alignment.max()))
    true,wrong=values.chunk(2)
    positive=part(true)
    negative=part(wrong)
    return dict(right=positive,wrong=negative,acquired=int((peak>=THRESHOLD).sum()),
        peak=float(peak.mean()),weight=float(drive.mean()),rms=float(error.mean().sqrt()),
        passed=bool(positive["correct"]>=.98*N and not positive["events"] and
                    not negative["read"] and not negative["events"]))


@torch.no_grad()
def run(a):
    net,d=assembly.load(a.checkpoint,"cpu")
    assert type(net) in (Neighbour,Focal)
    seed=net.core.seed
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    origin=MEASURE+seed
    pad=w.Pad("cpu")
    words=conversation(N)[0][0]
    correct=pad.image(words,origin)
    wrong=pad.image(words,origin,arm="foreign")
    data=torch.cat((correct.frame,wrong.frame))
    assert torch.equal(correct.frame[:,8:],wrong.frame[:,8:])
    assert all(s[0]=="Q" for s in words)
    expected=pad.charset.index("Q")
    table=[]
    setup=dict(seed=seed,checkpoint=a.checkpoint,stage=d["config"]["stage"],device="cpu",
           privileged=True,origin=origin,n=N,usd=0,os_input=False,sources=ck.source(),at=now())
    ck.record(folder/"settings.json",setup)
    for k,method in CONDITIONS:
        scene,tile=show(data,k,method)
        digest=hashlib.sha256(scene[:,0].contiguous().numpy().tobytes()).hexdigest()
        peak=response(tile,net.marker,k)
        size=torch.full((len(data),),k,dtype=torch.long)
        if type(net) is Focal:
            before,clean,mixed,drive=optical(scene,size,peak,net.offsets,net.remap,net.levels)
            samples=(("direct",before),("forced",clean),("adaptive",mixed))
        else:
            samples=(("direct",nominal(scene,size)),)
            drive=peak*0.
        original=None
        for label,view in samples:
            x=evidence(net,view,expected)
            err=(view[:,0]-data).square().mean((1,2))
            weight=drive if label=="adaptive" else torch.full_like(peak,float(label=="forced" and k>16))
            marks=score(x,peak,err,weight)
            if original is None:
                original=x
            lost=((original[:N,3]>.5)&(x[:N,3]<.5)).sum()
            assert x.isfinite().all()
            row=dict(k=k,method=method,mode=label,digest=digest,lost=int(lost),**marks)
            table.append(row)
            print(k,method,label,"right",row["right"]["correct"],"wrong",row["wrong"]["read"],
                 "focus",round(row["right"]["mean"],4),"light error",round(row["rms"],4),flush=True)
        del scene,tile,samples
    ck.record(folder/"onset.json",dict(seed=seed,origin=origin,tag=d["config"]["stage"],rows=table))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    run(p.parse_args())
