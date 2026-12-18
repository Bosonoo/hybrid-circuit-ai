"""Two physical strokes from one printed line, same starting board for four visits."""
import argparse
from pathlib import Path
import itertools
import hashlib
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
import checkpoint as ck
from coat import Coat
from colour_life import optical
import contract as io
from draft_test import surface as original
from duet import Duet
from duet_grade import score,totals
import duet_school as school
import ink_board as paper
import paper_window as w
from trainer import now
from visit_full import fp
from word_contact import unpack
from word_eval import stack_pages
import word_world as words


TICKS=448


def surface(device,origin,n):
    board,body=original(device,origin,n)
    board.interrupt[:3*n].fill_(TICKS+1)
    rng=np.random.default_rng(origin+521)
    points=rng.uniform([29.,38.],[60.,86.],(n,2))
    assert len(set(map(tuple,points)))==n
    pos=torch.tensor(points,dtype=torch.float32,device=device).repeat(4,1)
    return board,io.rest(pos)


def inspect(model,st):
    if not isinstance(model,Duet):
        return [None]*len(st.held)
    x=unpack(st.retina)[0]
    vote,permit=model.retina.admission(x)
    return torch.cat((vote,permit,x[:,-1:]),1).tolist()


class Trial:
    def __init__(self,net,device,n):
        self.net=net
        self.pad=w.Pad(device)
        self.n=n
        self.reader=self.hand=None

    @torch.no_grad()
    def run(self,origin,group,style,fixture):
        net,pad,n=self.net,self.pad,self.n
        lines,labels=school.panel(origin,n,group,style)
        page=stack_pages(pad,lines,origin+307)
        board,body=surface(pad.device,origin,n)
        initial=w.initial(net,page)._replace(body=body)
        if self.reader is None:
            self.reader=w.Loop(net,pad,page)
        after,read=self.reader.run(page,initial,words.FRAMES)
        reads=optical(pad,read,lines)
        vis=inspect(net,after.live)
        st=paper.blank(after)
        obs,stop=paper.observe(board,st)
        assert not stop.any() and not st.canvas.any()
        assert torch.equal(page.frame[:n],page.frame[-n:])
        assert torch.equal(obs.pixels,obs.pixels.roll(n,0)) and torch.equal(obs.cursor,obs.cursor.roll(n,0))
        assert torch.equal(obs.pixels[:,0],obs.pixels[:,2])
        if self.hand is None:
            self.hand=paper.Loop(net,board,st)
        finish,tape=self.hand.run(board,st,TICKS)
        rows=score(initial.live,finish,tape,labels,reads,vis,fixture,st.body.cursor)
        return dict(seed=net.core.seed,origin=origin,group=group,style=style,layouts=n,
            ticks=TICKS+words.FRAMES,summary=totals(rows),rows=rows,
            board=hashlib.sha256(obs.pixels.cpu().numpy().tobytes()).hexdigest())


@torch.no_grad()
def main(a):
    school.verify()
    net,d=assembly.load(a.checkpoint,a.device)
    stage=d["config"]["stage"]
    if a.arm=="parent":
        assert type(net) is Coat and stage=="rehearse_concord"
    else:
        assert isinstance(net,Duet)
        net.cut_motion=a.arm=="feedback"
        net.retina.cut_order=a.arm=="order"
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    origins=(school.FIXTURE,) if a.fixture else a.origins
    cells=(("held","new"),) if a.fixture else school.STRESS if a.stress else school.CELLS
    n=4 if a.fixture else 48
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=a.checkpoint,device=a.device,
             at=now(),stage=stage,digest=fp(a.checkpoint),origins=origins,sources=ck.source(),
             layouts=n,cells=cells,arm=a.arm,fixture=a.fixture,stress=a.stress,os_input=False,usd=0))
    runner=Trial(net,a.device,n)
    for o,(g,s) in itertools.product(origins,cells):
        start=time.perf_counter()
        result=runner.run(o,g,s,a.fixture)
        result.update(seconds=time.perf_counter()-start,stage=stage,arm=a.arm)
        ck.record(folder/f"duet_{o}_{g}_{s}.json",result)
        h=result["summary"]
        z=[v for k,v in h.items() if k!="both"]
        print(o,g,s,[v["complete"] for v in z],"unsafe",sum(v["unsafe"] for v in z),
              "both",h["both"],[v["first"] for v in z],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--device",default="cuda")
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--fixture",action="store_true")
    mode.add_argument("--stress",action="store_true")
    cli.add_argument("--arm",choices=("base","feedback","order","parent"),default="base")
    cli.add_argument("--origins",nargs="+",type=int,default=school.ORIGINS)
    main(cli.parse_args())
