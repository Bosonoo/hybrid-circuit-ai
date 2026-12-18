"""Aperture-only character comparison. No window search or dialogue credit."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import hashlib
import torch
import assembly
import checkpoint as ck
import contract as io
import paper_window as w
from focal import optical
from focal_lab import response
from focal_probe import show,CONDITIONS
from quiet_ink import QuietInk,contrast,strength,inhibit
from trainer import now


ORIGIN=16952011
COUNT=16
PER=8


def sample(pad,origin,font,faint,light):
    g=torch.Generator().manual_seed(origin)
    n=COUNT
    blank=pad.charset.index(" ")
    assert len(pad.glyphs[font])==66
    trace=torch.cat((torch.arange(66).repeat(PER),torch.full((48*n-66*PER,),blank)))
    indices=trace[torch.randperm(len(trace),generator=g)].reshape(n,48)
    ink=pad.glyphs[font,indices].reshape(n,3,16,16,8).transpose(2,3).reshape(n,48,128)
    drawing=torch.zeros(n,128,128)
    drawing[:,:8,:8]=pad.caret
    drawing[:,:16,16:32]=pad.light
    drawing[:,16:64]=ink
    start=.06+.15*torch.rand(n,1,1,generator=g)
    gain=.065 if faint else .48+.28*torch.rand(n,1,1,generator=g)
    frame=start+gain*drawing
    if not light:
        frame=1.-frame
    return frame,indices


def currents(plane):
    cells=plane[:,16:64].reshape(len(plane),3,16,16,8).transpose(2,3).reshape(len(plane),48,128)
    flat=cells[...,:8].sort(-1).values[...,3:4]
    val=(cells-flat).abs()
    native=val/val.amax(-1,keepdim=True).clamp_min(.025)
    level=strength(cells,torch.ones_like(cells),contrast(plane)[:,None])
    return native,level


def counter(value,old,new,target,mask):
    n=int(mask.sum())
    unaltered=old[mask]==target[mask]
    right=new[mask]==target[mask]
    return dict(n=n,before=int(unaltered.sum()),after=int(right.sum()),
                lost=int((unaltered&~right).sum()),gained=int((right&~unaltered).sum()),
                maximum=float(value[mask].max()),minimum=float(value[mask].min()))


def verify(net,patch,values):
    # Exercise the actual retinal path for different cell phases. The
    # supplied scan index is purposely independent of the true glyph.
    n=len(patch)
    st=net.initial(n)
    which=torch.arange(n)*7%48
    select=torch.nn.functional.one_hot(which,48).float()
    st=st._replace(scan=select)
    xy=patch.new_tensor([[76.,124.]]).repeat(n,1)
    body=io.rest(xy)
    obs=io.Observation(patch,xy,body.displacement,body.buttons,body.keys,
                  torch.full((n,),.02),torch.zeros(n),torch.ones(n,dtype=torch.bool))
    eye=st.retina._replace(gaze=st.scan @ net.row_pos)
    packet,_=net.retina.sample(obs,eye)
    real=net.currents(obs,packet,st)[:,64:192]
    delta=float((values[torch.arange(n),which]-real).abs().max())
    assert delta<.00001,delta
    return delta


@torch.no_grad()
def run(a):
    net,d=assembly.load(a.checkpoint,"cpu")
    assert type(net) is QuietInk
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
                # Reuse the exact same cells in opposite polarity, display
                # contrast and every optical condition for causal comparison.
                face,truth=sample(pad,ORIGIN+seed+1009*font,font,faint,light)
                for k,method in CONDITIONS:
                    raw,tile=show(face,k,method)
                    signal=response(tile,net.marker,k)
                    patch=optical(raw,torch.full((len(face),),k),signal,net.offsets,
                                  net.remap,net.levels)[2]
                    normal,energy=currents(patch[:,0])
                    after=inhibit(normal,energy,torch.ones_like(energy,dtype=torch.bool),net.sensitivity)
                    basic=net.read(normal).argmax(-1)
                    corrected=net.read(after).argmax(-1)
                    errors=[]
                    for j in range(66):
                        mask=truth==j
                        bad=int(((corrected!=truth)&mask).sum())
                        if bad:
                            errors.append([j,bad,int(mask.sum())])
                    plain=counter(energy,basic,corrected,truth,truth==blank)
                    visible=counter(energy,basic,corrected,truth,truth!=blank)
                    start=counter(energy,basic,corrected,truth,(truth==65)|(truth==0))
                    passed=all(z["after"]>=.99*z["n"] for z in (plain,visible)) and not visible["lost"]
                    delta=verify(net,patch[:4],after[:4])
                    rows.append(dict(font=font,faint=faint,light=light,k=k,method=method,
                         peak=float(signal.min()),aperture_delta=delta,blank=plain,ink=visible,
                         boundary=start,errors=errors,passed=passed,
                         digest=hashlib.sha256(raw[:,0].numpy().tobytes()).hexdigest()))
                print(font,faint,light,[[(r[t]["before"],r[t]["after"]) for t in ("blank","ink")]
                        for r in rows[-7:]],flush=True)
    ck.record(folder/"contrast.json",dict(**meta,rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
