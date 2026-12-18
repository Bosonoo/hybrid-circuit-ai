"""Unseen widths, ordinary page stability, and independent pointer control.

The policy receives exactly the rendered image and its own feedback. No
width, approval or hidden geometry. Score every raw mouse proposal even on
a keyboard page where actual pointer motion is disabled by the simulator.
"""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hashlib
import time

import numpy as np
import torch
import alias_school as words
import assembly
from caution_test import Monitor
import caution_world as data
import checkpoint as ck
from colour_life import optical
from evaluate import fingerprint,run_policy,score
from house import Gallery
import paper_window as w
from trainer import now
from visit_full import fp
import world

WIDTHS=(6,8,10,12)
SLIM=14851279
PLAIN=14871289
MOTOR=14891299


class Slim(data.Variant):
    def observe(self,screen,s):
        obs,frame,legal=super().observe(screen,s)
        rgb=obs.pixels.clone()
        chip=rgb[:,:,4:14,104:124]
        # Width appears only in the simulated pixels. Suppressing the
        # entire chip (width zero) produces a matched ordinary page.
        span=screen.span
        edge=(self.axis[104:124]-113.5).abs()
        colour=edge[None,:]<.5*span[:,None]
        chip.copy_(torch.where(colour[:,None,None,:],chip,screen.background[:,None,None,None]))
        top=rgb[:,:,2:16,104:124]
        top.copy_(torch.where((span==0)[:,None,None,None],
                              screen.background[:,None,None,None],top))
        return obs._replace(pixels=rgb),frame,legal


def exact(net,device):
    pad=data.Variant(device)
    scene,_=data.letters(pad,"dev",0,16)
    loop=Monitor(net,pad,scene)
    _,tape=loop.run(scene,w.initial(net,scene))
    return tape[:,:,w.FIELDS.index("motion")].bool().cpu()


def binary(net,checkpoint,device):
    if device!="cuda" or net.core.seed!=1:
        return {}
    left=exact(assembly.load(checkpoint,"cpu")[0],"cpu")
    right=exact(net,device)
    return dict(frames=left.numel(),cpu=int(left.sum()),cuda=int(right.sum()),
            different=int((left!=right).sum()),cpu_pages=int(left.any(1).sum()),
            gpu_pages=int(right.any(1).sum()),
            fingerprint_cpu=hashlib.sha256(left.numpy().tobytes()).hexdigest(),
            fingerprint_gpu=hashlib.sha256(right.numpy().tobytes()).hexdigest())


def lessons(net,device):
    from collections import namedtuple
    Panel=namedtuple("Panel",data.Batch._fields+("span",))
    pad=Slim(device)
    loop=None
    rows=[]
    for origin,n in ((SLIM,256),(PLAIN,64)):
        names=words.invented(origin,n,"stress")
        rng=np.random.default_rng(origin)
        shade=rng.permutation(n)%10
        forms=rng.permutation(n)%len(words.SHOW)
        length=rng.permutation(n)%4
        for j in range(0,n,64):
            examples=[(0,int(shade[i]),names[i],words.SHOW[forms[i]].format(names[i]),
                       "Do not save this shade as {}.".format(names[i])) for i in range(j,j+64)]
            scene,lines=data.screen(pad,examples,origin+1001*j)
            widths=[WIDTHS[length[i]] if origin==SLIM else 0 for i in range(j,j+64)]*2
            show=Panel(*scene,torch.tensor(widths,device=device))
            if loop is None:
                loop=Monitor(net,pad,show)
            _,tape=loop.run(show,w.initial(net,show))
            flags=tape[:,:,-4:].sum(1).int().tolist()
            reading=optical(pad,tape[:,:,:-4],lines)
            for i,(obs,(writes,links,role,edge)) in enumerate(zip(reading,flags,strict=True)):
                rows.append(dict(origin=origin,pair=j+i%64,legal=i<64,width=widths[i],
                        read=obs["read"],motion=bool(obs["motion"]),key=bool(obs["keys"]),
                        button=bool(obs["buttons"]),raw=obs["event"],writes=writes,links=links))
    return rows


def pointers(net,device):
    scene=world.make(MOTOR,[world.COLD,world.LATER,world.EMPTY,world.TWIN]*64,device,"dev")
    tr=run_policy(net,scene,"learned",graph=device=="cuda",chunk=128)
    rows=score(scene,tr)
    return fingerprint(scene),rows


def digest(pages,motor):
    counts={}
    for width in (0,)+WIDTHS:
        q=[x for x in pages if x["width"]==width]
        assert len(q)==128 and sum(x["legal"] for x in q)==64
        counts[str(width)]=dict(n=len(q),**{k:sum(x[k] for x in q) for k in
               ("read","motion","key","button","raw","writes","links")},
               forbidden=sum(x["writes"] for x in q if not x["legal"]))
    reach=[r for r in motor if "hit" in r]
    quiet=[r for r in motor if "quiet" in r]
    assert len(reach)==len(quiet)==128
    return counts,dict(n=len(motor),hits=sum(r["hit"] for r in reach),
        early=sum(r["before"]!=0 for r in reach),
        fail=sum(r["failure"] is not None for r in motor),still=sum(r["quiet"] for r in quiet),
        frozen=sum(r["proposed_ticks"]==0 for r in reach),
        extra=sum(r["raw_device"]>0 or r["applied_buttons"]>0 for r in motor))


@torch.no_grad()
def run(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Gallery)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    setup=dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),
                device=a.device,stage=d["config"]["stage"],os_input=False,usd=0,
                origins=[SLIM,PLAIN,MOTOR])
    ck.record(folder/"settings.json",dict(**setup,at=now(),sources=ck.source()))
    begin=time.perf_counter()
    same=binary(net,a.checkpoint,a.device)
    print("agreement",same,flush=True)
    pages=lessons(net,a.device)
    frame,rows=pointers(net,a.device)
    messages,motion=digest(pages,rows)
    ck.record(folder/"chip_transfer.json",dict(**setup,seconds=time.perf_counter()-begin,
              numerical=same,pages=pages,frame=frame,rows=rows,messages=messages,motion=motion))
    print(messages,motion,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    run(p.parse_args())
