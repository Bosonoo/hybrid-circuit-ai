"""FRONTISPIECE. Check question independence, branching and strict grading."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frontispiece_run import task,body,present
from inset_cell import Inset,Sheet,FEATURE,DIGITS
from turnpage_cell import Return
from types import SimpleNamespace
from unittest.mock import patch


class Pins:
    def encode(self,v):
        return Sheet(torch.zeros(32,FEATURE),torch.zeros(32,DIGITS,dtype=torch.int32))


def main():
    fixed=task.seal()
    assert task.mark(dict(text="Rose",reason="end"),"Bob","Rose","Tim")["alt"]==1
    assert not task.mark(dict(text="Rose",reason="limit"),"Rose","Bob","Rose")["ok"]
    assert not task.mark(dict(text="Rose.",reason="end"),"Rose","Bob","Rose")["ok"]
    rows=[]
    for panel in task.PANELS:
        for d in (0,1):
            for j in range(task.N):
                x=dict(eligible=1,different=1,look=1,effort=1,direct=0,granted=1,blank=0,selected=1,
                     partner=1,repaired=1,spoiled=0,strong=1,raw=1,trial=1,available=1,strongest=1,
                     fresh=1,lost_forced=0,extra_forced=0,local=0,given_local=0,prior=0,given_prior=0)
                rows.append(dict(panel=panel,j=j,draw=d,question=task.questions("ending")[j],**x))
    summary=task.score(rows)
    assert summary["both"]==24 and summary["net10"]==432
    assert task.decide(summary,1)
    for key,value in (("eligible",11),("different",6),("spoiled",2),("both",1),("prior",47)):
        assert not task.decide(dict(summary,**{key:value}),1)
    rows[2]["strong"]=0
    assert task.score(rows)["both"]==23
    # A denied route never evaluates even the display function.
    trace=[]
    screen=SimpleNamespace(read=lambda route,j:trace.append((route,j)) or np.empty(0,np.int16))
    net=Inset()
    field=Return(net)
    writer=SimpleNamespace(field=field,pins=Pins(),port=SimpleNamespace(mask=None))
    stage=(torch.zeros(3,4096),(),torch.zeros(3,32,FEATURE))
    with patch.object(body.base,"decode_batch",return_value=(None,None)):
        out=present(writer,stage,screen,"own",[False,True,False])
    assert trace==[("own",1)] and not out[2].level.ne(0.).any()
    print("FRONTISPIECE outcomes, pairs, control and denial OK",fixed)


if __name__=="__main__":
    main()
