"""R3ROLE. Paired outcomes, message geometry and synthetic scoring."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from role_world import scene,make_words,replace,LESSONS,STYLES
from role_report import grade
from role_cell import WORDS,CHARS


def check():
    d=scene(2773,"short",8)
    n=len(d.w.targets)
    for u in LESSONS:
        a,film,q=make_words(d,u)
        assert len(a)==2 and film.shape==(n,2,5,64) and set(q)==set(STYLES)
        for p in [*a,*q.values()]:
            assert not p.tokens[:,:,WORDS:].any() and not p.tokens[:,:,:,CHARS:].any()
        for p in q.values():
            w=replace(d.w,p)
            assert torch.equal(w.events.tokens[:,10:11],p.tokens)
            assert torch.equal(w.events.pixels,d.w.events.pixels)
        index=torch.arange(n)^int(u=="same")
        t=w.targets[index,6:9]
        answer=torch.cat((t[:,:,:1],torch.zeros_like(t[:,:,:1]),t[:,:,1:]),-1)
        rec=dict(response=answer.tolist(),change=w.permanent[index,0].tolist(),launched=[1]*n)
        assert grade(rec,w,u)["passed"]==1
        rec["response"][0][2][-1]=71
        row=grade(rec,w,u)
        assert row["complete"]==87.5 and row["quartet"]==50. and row["passed"]==0
    print("messages, corresponding edits, delayed unaffected answer and quartets ok")


if __name__=="__main__":
    torch.set_num_threads(1)
    check()
