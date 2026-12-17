"""R3ROLER. Paired outcomes, message geometry and synthetic scoring."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from span_world import scene,make,replace,LESSONS,STYLES,donor
from span_report import grade
from role_cell import WORDS,CHARS
from span_cell import trace


def check():
    drive=torch.tensor([[1.,0.,0.,0.,0.,0.,0.,0.,0.]])
    contact=torch.tensor([[0,0,1,1,1,0,0,0,0]]).bool()
    assert trace(drive,contact).int().tolist()[0]==[0,0,1,0,0,0,0,0,0]
    assert trace(drive,contact,False).int().tolist()[0]==[0,0,1,1,1,0,0,0,0]
    d=scene(2773,"short",16)
    n=len(d.w.targets)
    for u in LESSONS:
        a,film,q=make(d,u,2773)
        assert len(a)==2 and film.shape==(n,2,5,64) and set(q)==set(STYLES)
        for p in [*a,*q.values()]:
            assert not p.tokens[:,:,WORDS:].any() and not p.tokens[:,:,:,CHARS:].any()
        for p in q.values():
            w=replace(d.w,p)
            assert torch.equal(w.events.tokens[:,10:11],p.tokens)
            assert torch.equal(w.events.pixels,d.w.events.pixels)
        index=donor(w,u,2773)
        if u=="shared":
            assert torch.equal(film[:,1,4].eq(film[:,1,3]).all(-1),w.permanent[index,0].bool())
        t=w.targets[index,6:9]
        answer=torch.cat((t[:,:,:1],torch.zeros_like(t[:,:,:1]),t[:,:,1:]),-1)
        rec=dict(response=answer.tolist(),change=w.permanent[index,0].tolist(),launched=[1]*n)
        assert grade(rec,w,u,2773)["passed"]==1
        rec["response"][0][2][-1]=71
        row=grade(rec,w,u,2773)
        assert row["complete"]==93.75 and row["quartet"]==75. and row["passed"]==0
    print("messages, corresponding edits, delayed unaffected answer and quartets ok")


if __name__=="__main__":
    torch.set_num_threads(1)
    check()
