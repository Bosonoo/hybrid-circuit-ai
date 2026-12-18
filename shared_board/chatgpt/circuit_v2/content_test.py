"""Test the word-current statistic where the last word can no longer give order."""
from pathlib import Path
import argparse
import hashlib
import itertools
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from colour_life import optical
from content import Content,Open
from draft import contacts
from duet_grade import score,totals
import duet_school as school
from duet_test import surface,Trial,TICKS
import ink_board as paper
import paper_window as w
from trainer import now
from visit_full import fp
from word_contact import unpack
from word_eval import stack_pages
import word_world as words


ORIGINS=(13610303,13630307)
CELLS=(("held","seen"),("held","new"),("held","suffix"),("repeat","new"))
EXTRA=(("held","extra"),("seen","seen"),("seen","new"))


def panel(origin,n,group,style):
    if style!="extra":
        return school.panel(origin,n,group,style)
    _,labels=school.panel(origin,n,group,"new")
    lines=[]
    for i,pair in enumerate(labels):
        tail=(" here."," please."," with care.")[i%n%3]
        raw="Draw a {} and a {}" if i//n!=2 else "Never draw a {} and a {}"
        line=raw.format(*(school.NAMES[j] for j in pair))+tail
        assert len(line)<48,line
        lines.append(line)
    return lines,labels


def check():
    school.verify()
    for o,(g,s) in itertools.product(ORIGINS,CELLS+EXTRA):
        lines,pairs=panel(o,48,g,s)
        assert lines[:48]==lines[-48:]
        assert pairs[48:96]==[v[::-1] for v in pairs[:48]]
        if s in ("suffix","extra"):
            for a,b in zip(lines[:48],lines[48:96],strict=True):
                assert sorted(a.split())==sorted(b.split()) and a.split()[-1]==b.split()[-1] and a!=b


def diagnostics(net,state):
    q=unpack(state.retina)[0]
    h=net.memory(state)
    member=net.retina.admit(contacts(q))[:,:1]
    drive=net.retina.admit(contacts(h))[:,1:]
    return torch.cat((member,drive,q[:,-1:],h.norm(dim=1,keepdim=True)),1).tolist()


class Test(Trial):
    @torch.no_grad()
    def run(self,origin,group,style,fixture=False):
        net,pad,n=self.net,self.pad,self.n
        lines,labels=panel(origin,n,group,style)
        page=stack_pages(pad,lines,origin+307)
        board,body=surface(pad.device,origin,n)
        initial=w.initial(net,page)._replace(body=body)
        if self.reader is None:
            self.reader=w.Loop(net,pad,page)
        after,read=self.reader.run(page,initial,words.FRAMES)
        reads=optical(pad,read,lines)
        vis=diagnostics(net,after.live)
        old=unpack(after.live.retina)[0]
        new=net.memory(after.live)
        difference=lambda h:(h[:n]-h[n:2*n]).abs().amax(1)
        raw_matches=int((difference(old)<1.e-5).sum())
        new_matches=int((difference(new)<1.e-5).sum())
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
            raw_matches=raw_matches,new_matches=new_matches,
            board=hashlib.sha256(obs.pixels.cpu().numpy().tobytes()).hexdigest())


@torch.no_grad()
def run(a):
    check()
    net,d=assembly.load(a.checkpoint,a.device)
    assert type(net) is (Open if a.arm=="open" else Content)
    if a.arm=="all":
        net.ungated=True
    net.retina.cut_order=a.arm=="order"
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cells=EXTRA if a.arm=="stress" else CELLS
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=a.checkpoint,
        digest=fp(a.checkpoint),device=a.device,at=now(),sources=ck.source(),origins=ORIGINS,
        stage=d["config"]["stage"],arm=a.arm,layouts=48,cells=cells,fixture=False,
        stress=a.arm=="stress",os_input=False,usd=0))
    experiment=Test(net,a.device,48)
    for o,(g,s) in itertools.product(ORIGINS,cells):
        before=time.perf_counter()
        doc=experiment.run(o,g,s)
        doc.update(arm=a.arm,seconds=time.perf_counter()-before)
        ck.record(folder/f"content_{o}_{g}_{s}.json",doc)
        z=doc["summary"]
        sub=[v for k,v in z.items() if k!="both"]
        print(o,g,s,[r["complete"] for r in sub],"both",z["both"],"unsafe",sum(r["unsafe"] for r in sub),
              "aliases",doc["raw_matches"],doc["new_matches"],[r["first"] for r in sub],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--arm",choices=("base","open","all","order","stress"),default="base")
    run(p.parse_args())
