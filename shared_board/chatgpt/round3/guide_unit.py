"""R3GUIDE. Test grading and whether answer indices leak into the screen."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from guide_world import scene,panels
from guide_cell import ARMS,LOOKS
from guide_report import grade


def check():
    n=8
    d=scene(2673,"carrier",n)
    w=d.w
    t=w.targets
    y=torch.cat((t[:,:,:1],torch.zeros_like(t[:,:,:1]),t[:,:,1:]),-1)
    row=dict(words=y.tolist(),changed=w.permanent[:,[0,1,0]].tolist(),steps=[])
    screens=[]
    for j in range(3):
        s=panels(w,231,j)
        screens.append(s)
        alternative=panels(w._replace(targets=t.roll(1,0)),231,j)
        assert torch.equal(s.pixels,alternative.pixels)
        assert torch.equal(s.centres,alternative.centres)
        arms={}
        for a in ARMS:
            p=s.centres[torch.arange(n),t[:,3*j+1,1]]
            if a=="exchange":
                p=p[torch.arange(n)^1]
            missing=a=="missing"
            peak=torch.zeros(n) if missing else torch.ones(n)
            arms[a]=dict(looks=p[:,None].expand(n,LOOKS,2).int().tolist(),
                         values=peak[:,None].expand(n,LOOKS).tolist(),
                         end=p.tolist(),moved=peak.tolist(),peak=peak.tolist(),last=[0.]*n)
        row["steps"].append(dict(arms=arms,screen=s.proof()))
    r=grade(row,d,screens)
    assert r["predict"]["complete"]==100 and r["exchange"]["wanted"]==0
    assert r["exchange"]["opposite"]==100 and r["missing"]["quiet"]==100
    row["words"][0][7][8]=999
    r=grade(row,d,screens)
    assert r["predict"]["complete"]==87.5 and r["predict"]["quartet"]==50
    print("synthetic record, screen and bad response checked")


if __name__=="__main__":
    torch.set_num_threads(1)
    check()
