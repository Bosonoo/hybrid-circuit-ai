"""WORKORDER. Same lexical relay, two uses for the current into the last author layer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchplate_say as speech
import switchplate_cell as plate
from switchplate_cell import WIDTH,BITS,ADDR,torch,F
from playhouse_teach import N,SLOTS,u
from bookcloth_cell import empty

ARMS=("tool","need")


def drive(net,signals,seen,focus,read,arm):
    assert arm in ARMS
    belief=focus.softmax(1)
    offer=(belief[:,None]@seen[1][:,:,ADDR:ADDR+WIDTH*BITS]).reshape(-1,WIDTH,BITS)
    need=F.normalize(offer,dim=-1,eps=.05)
    original=signals[:,:WIDTH]
    delta=read[:,:,None]*(need-original)
    interface=original+delta*float(arm=="need")
    return net.inlet(interface,seen,"focus")


@torch.no_grad()
def listen(net,info):
    bank=net.floor.initial(N)
    old=empty(bank)
    history=[]
    for k in range(SLOTS):
        seen=tuple(t[k::SLOTS]for t in info)
        bank,(sig,mode),_,old,prior,_,_,extra=plate.step(
            net.floor,net.threader,net.switchplate,bank,seen,old,"both")
        history.append((sig,mode,prior,extra[1],extra[5]))
    return tuple(torch.stack(group,1)for group in zip(*history,strict=True))


def apply_current(net,x,info):
    sig,m,prior,focus,read=listen(net,info)
    local=drive(net,sig.flatten(0,1),info,focus.flatten(0,1),read.flatten(0,1),net.inlet.workorder)
    electrical,enabled,begin=u.emit(x,local.reshape(N,SLOTS,640))
    return sig,m,prior,electrical,enabled,begin


class Talk(speech.Talk):
    def drive(self,signals,features,telemetry):
        assert self.arm=="focus"
        return drive(self.net,signals,features,telemetry[1],telemetry[5],self.net.inlet.workorder)
