"""Compare two views of the same measured pixels before judging whole visits."""
import argparse
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F
import assembly
import checkpoint as ck
from focal import optical
from focal_lab import response
from focal_probe import show,CONDITIONS
from ink_probe import sample,currents,counter,verify,COUNT,PER
from kernel_view import Kernel
import paper_window as w
from quiet_ink import inhibit
from trainer import now


ORIGIN=17432329
VIEWS=CONDITIONS+((20,"smooth"),(24,"smooth"))


def view(face,k,method):
    if method!="smooth":
        return show(face,k,method)
    size=k*8
    image=F.interpolate(face[:,None],size=(size,size),mode="bicubic",
                        align_corners=False,antialias=True).clamp(0.,1.)
    raw=F.pad(image,(0,192-size,0,192-size),mode="replicate").expand(-1,3,-1,-1)
    return raw,image[:,:,:k,k:2*k]


def read(net,patch):
    x,level=currents(patch[:,0])
    data=inhibit(x,level,torch.ones_like(level,dtype=torch.bool),net.sensitivity)
    return net.read(data).argmax(-1),level,data


def panel(net,face,truth,blank,k,method):
    raw,tile=view(face,k,method)
    side=torch.full((len(raw),),k,dtype=torch.long)
    peak=response(tile,net.marker,k)
    parent=optical(raw,side,peak,net.offsets,net.remap,net.levels)[2]
    patch,fraction,drive=net.sample(raw,side,peak)
    old,_,_=read(net,parent)
    new,level,x=read(net,patch)
    if method=="nearest":
        assert torch.equal(parent,patch)
    ink=counter(level,old,new,truth,truth!=blank)
    spaces=counter(level,old,new,truth,truth==blank)
    def rms(image):
        return float((face-image[:,0]).square().mean().sqrt())
    errors=[]
    for j in torch.unique(truth[new!=truth]).tolist():
        errors.append([j,int(((truth==j)&(new!=truth)).sum()),int((truth==j).sum())])
    passed=all(v["after"]>=.99*v["n"] for v in (ink,spaces))
    if method in ("nearest","bilinear"):
        passed=passed and not ink["lost"]
    return dict(k=k,method=method,rms=rms(patch),before=rms(parent),ink=ink,blank=spaces,
        aperture_delta=verify(net,patch[:4],x[:4]),drive=float(drive.mean()),
        pressure=float(fraction.mean()),minimum=float(fraction.min()),maximum=float(fraction.max()),
        digest=hashlib.sha256(raw[:,0].numpy().tobytes()).hexdigest(),peak=float(peak.min()),
        errors=errors,passed=passed)


@torch.no_grad()
def run(a):
    net,d=assembly.load(a.checkpoint,"cpu")
    assert type(net) is Kernel
    seed=net.core.seed
    pad=w.Pad("cpu")
    blank=pad.charset.index(" ")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,stage=d["config"]["stage"],checkpoint=a.checkpoint,origin=ORIGIN+seed,
         n=COUNT,repeat=PER,blank=blank,device="cpu",privileged=True,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),at=now()))
    rows=[]
    for font in (0,1,2):
        for faint in (False,True):
            for light in (False,True):
                face,truth=sample(pad,ORIGIN+seed+1009*font,font,faint,light)
                for k,method in VIEWS:
                    result=panel(net,face,truth,blank,k,method)
                    rows.append(dict(font=font,faint=faint,light=light,**result))
                print(font,faint,light,[(round(r["pressure"],2),r["ink"]["after"],r["blank"]["after"])
                        for r in rows[-len(VIEWS):]],flush=True)
    ck.record(folder/"compare.json",dict(**meta,rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
