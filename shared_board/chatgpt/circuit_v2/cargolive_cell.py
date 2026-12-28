"""CARGOLIVE. Return the write geometry in the same recurrent state as the body and bank."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cargo_cell import step,torch
from pavilion_cell import Talk as Range


def update(floor,layer,reader,bank,seen,past,reg,mode):
    # Keep CARGO unchanged. Its identity matrix is made on the current default device.
    with torch.device(bank.device):
        return step(floor,layer,reader,bank,seen,past,reg,mode)


class Contact(Range):
    """Local to exactly one call to say. No state is kept between visits on the object."""

    def signals(self,net,layer,bank,features,past):
        assert self.current is not None and self.after is None
        record,self.after,details=update(net.floor,layer,net.switchplate,
                       bank,features,past,self.current,self.mode)
        return record


class Writer(Range):
    def __init__(self,parent,mode):
        assert mode in ("register","source","balance","normal")
        super().__init__(parent,"both")
        self.write=mode

    @torch.no_grad()
    def say(self,lines,previous=None,limit=128,variant="both"):
        width=64 if self.write=="register"else 0
        if previous is None:
            before=None
            reg=self.clock.buf.new_zeros(len(lines),width,width)
        else:
            assert len(previous)==4
            before=previous[:3]
            reg=previous[-1]
        assert reg.shape==(len(lines),width,width)
        local=Contact(self,"both")
        local.current=reg
        local.after=None
        local.mode=self.write
        reply,state=local.say(lines,before,limit,variant)
        assert local.after.shape==reg.shape
        return reply,(*state,local.after)
