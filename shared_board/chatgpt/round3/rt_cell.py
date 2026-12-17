"""R3RETEACH. Can a new voltage replace its own older lesson?"""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from lrv_cell import Lex,choose
from lex_cell import BANK,ROWS,SIGNALS,VALUE

ARMS=("fifo","recency","word","both")


def put(bank,row,index):
    # The excited site moves to the head of the queue. Each site
    # before that position shifts once. Later ones remain in place.
    j=torch.arange(ROWS,device=bank.device)
    advanced=torch.cat((row[:,None],bank[:,:-1]),1)
    return torch.where((j[None,:]<=index[:,None])[:,:,None],advanced,bank)


class Relearn(Lex):
    def __init__(self,tag,rule="both"):
        super().__init__(tag)
        self.rule=rule

    def revise(self,bank,new):
        if self.rule=="fifo":
            return new
        if self.rule=="recency":
            # After one later lesson this row still retains 80 percent.
            reduced=new.clone()
            reduced[:,1:,-1]*=.8
            return reduced
        row=new[:,0]
        key,ctx,_,live=bank.split((SIGNALS,64,VALUE,1),-1)
        heard=self.lens.overlap(row[:,None,:SIGNALS],key,live.transpose(-1,-2)).squeeze(1)
        icon=row[:,None,SIGNALS:SIGNALS+64]
        familiar=(icon @ ctx.transpose(-2,-1)).squeeze(1).clamp(0.,1.)
        v=heard.pow(12)*live[:,:,0]
        if self.rule=="both":
            v=v*familiar.pow(8)
        else:
            assert self.rule=="word"
        peak,site=v.max(-1)
        loc=torch.where(peak>.4,site,ROWS-1)
        return put(bank,row,loc)

    def observe(self,packet,state=None,film=None,force=None):
        out=super().observe(packet,state,film,force)
        if film is None:
            return out
        st,x,c,enabled,contact,mass=out
        watch=film[:,1].ne(film[:,3]).any(-1)&film[:,0].ne(0).any(-1)
        updated=self.revise(state.lessons,st.lessons)
        st=st._replace(lessons=choose(watch,updated,st.lessons))
        return st,x,c,enabled,contact,mass
