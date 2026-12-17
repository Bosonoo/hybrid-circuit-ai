"""R3GUIDER. Verify spatial arithmetic, the grader and known interventions."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from step_cell import templates,ARMS,LOOKS,reduce
from step_world import panels,case
from step_report import grade


def check():
    image=torch.arange(225).view(1,15,15).float()
    planes=templates(image)
    for i in range(16):
        x,y=i%4,i//4
        a=F.pad(image,(x,5-x,y,5-y))
        assert torch.equal(planes[:,i],reduce(a).flatten(1))
    n=8
    d=case(5843,"twin",n)
    w=d.w
    t=w.targets
    y=torch.cat((t[:,:,:1],torch.zeros_like(t[:,:,:1]),t[:,:,1:]),-1)
    row=dict(words=y.tolist(),changed=w.permanent[:,[0,1,0]].tolist(),steps=[])
    screens=[]
    for j in range(3):
        s=panels(w,8277,j,"twin")
        alt=panels(w._replace(targets=t.roll(1,0)),8277,j,"twin")
        assert torch.equal(s.pixels,alt.pixels) and torch.equal(s.centres,alt.centres)
        screens.append(s)
        controls={}
        for a in ARMS:
            p=s.centres[torch.arange(n),t[:,3*j+1,1]]
            if a=="exchange":
                p=p[torch.arange(n)^1]
            absent=a=="missing"
            peak=torch.zeros(n) if absent else torch.ones(n)
            path=p[:,None].expand(n,LOOKS,2).int().tolist()
            aux=peak[:,None].expand(n,LOOKS)
            controls[a]=dict(looks=path,starts=path,values=aux.tolist(),match=aux.int().tolist(),
                         permit=peak.int().tolist(),end=p.tolist(),moved=peak.tolist(),peak=peak.tolist(),
                         aim=p.int().tolist(),last=[0.]*n)
        row["steps"].append(dict(arms=controls,screen=s.proof()))
    r=grade(row,d,screens)
    assert r["pairs"]["complete"]==100 and r["exchange"]["wanted"]==0
    assert r["exchange"]["opposite"]==100 and r["missing"]["quiet"]==100
    row["words"][0][7][8]=999
    r=grade(row,d,screens)
    assert r["pairs"]["complete"]==87.5 and r["pairs"]["quartet"]==50
    print("spatial phase, independent screens and both grading directions ok")


if __name__=="__main__":
    torch.set_num_threads(1)
    check()
