"""LETTERHEAD. Check the measurement against independent small voltages, including priming."""
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from letterhead_run import torch,recent,example,FIX,free
from letterhead_report import pressure


def run():
    assert example.seal()==FIX
    torch.manual_seed(1309)
    class Toy:
        allowed=torch.tensor([False]*3+[True]+[False]*4+[True]*6)
        def say(self,lines,state,limit):
            assert state is None
            raw=torch.zeros(2,14)
            raw[:,2]=8
            raw[:,9]=2
            a=SimpleNamespace(book=torch.zeros(14,32),end=torch.eye(14)[3])
            choice=torch.zeros(2,17)
            choice[:,0]=32
            sig=torch.zeros(2,15,32)
            z=recent.project(a,choice,raw,sig)
            assert z.argmax(1).tolist()==[2,2]
            late=choice.flip(0).clone()
            late[0,:2]=torch.tensor([0.,32.])
            first=recent.project(a,late,raw,sig)
            last=recent.project(a,late.flip(0),raw,sig)
            assert first.argmax(1).tolist()==[3,2]and last.argmax(1).tolist()==[2,3]
            rec=dict(tape=dict(ids=[[3,-1],[9,3]]),attempt=[[3,-1],[2,3]],
                     solo=[[2,-1],[2,2]],routes=[[1,-1],[0,1]],prime=1)
            return rec,0
    before=recent.project
    answer,zero,t=free(Toy(),["a","b"],None)
    assert zero==0 and before is recent.project and t[0][1]==[0.,0.,0.]
    assert t[0][0][2]>0 and t[1][0][2]<0 and t[1][1][2]>0
    r=dict(output=answer,trace=t)
    assert pressure(r,0,0,"start")["relay"]==1
    assert pressure(r,1,0,"start")["issued"]==0
    assert pressure(r,1,None,"period")["reached"]==0
    assert pressure(r,1,1,"last")["stop"]==1
    class Halt(Toy):
        def say(self,*args,**kwargs):raise LookupError()
    try:free(Halt(),[],None)
    except LookupError:assert before is recent.project
    else:raise AssertionError()
    print("LETTERHEAD",FIX,"primed, raw, masked, natural end and restoration checks passed")


if __name__=="__main__":run()
