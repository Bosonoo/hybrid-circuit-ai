"""PLAYBILL. Grid, pressure ranking, tied stop and comparison tests."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playbill_run as m


def test():
    assert m.GROUP==36
    assert m.selected("new",13)==25 and m.selected("known",27)==3
    src=m.protocol()
    yy=torch.tensor([[[.2,.3,.4],[0.,1.,1.],[.1,.2,.3]]])
    assert m.unique_hit(yy,torch.tensor([[2,1,0]])).tolist()==[[True,False,False]]
    x=torch.zeros((m.N,36),dtype=torch.bool)
    x[3,26]=True
    x[3,13]=True
    assert m.pack(x)[3]==(1<<26)+(1<<13)
    rows=[dict(panel=p,j=j,mode=b,task=k,side=d,exact=(1<<36)-1,focus=(1<<36)-1)
          for p in m.task.SETS for j in range(48) for d in (0,1) for b in m.task.HOLD for k in m.task.TASKS]
    rows[0]["exact"]^=1<<32
    r=m.totals(rows)
    assert len(r)==360
    assert sum(s["varies"] for s in r)==2
    assert sum(s["always"]!=48 for s in r)==2
    assert m.compare(48,47,2,0)["page_led"]
    assert m.compare(48,2,47,0)["cue_led"]
    assert not m.compare(8,8,7,5)["page_led"]
    print("PLAYBILL",src,"checks OK")


if __name__=="__main__":
    test()
