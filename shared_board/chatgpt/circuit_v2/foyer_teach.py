"""FOYER. Accumulate a second timescale within the same LONGVIEW goal."""
from pathlib import Path
from contextlib import contextmanager
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stagecall_teach import torch,nn,u,ctl,answer,apply_current,serial,parallel,LOSS,PASSES,RATE,PINS,WIDTH,link
from stagecall_cases import c,N,SLOTS,ARMS as PRIOR
import stagecall_teach as practice
from longview_cell import Goal,book_cell,speakers
import playhouse_teach as common

ARMS=("fast","slow")
DEPTH=dict.fromkeys(ARMS,12)
RATES=dict(fast=.5,slow=1./64.)
AMPLITUDE=.75


class Sum(Goal):
    def __init__(self,original):
        super().__init__(original.contacts.in_features,original.mode,original.fast)
        self.load_state_dict(original.state_dict(),strict=True)
        self.tap=nn.Identity()
        self.speed=ARMS[0]

    def initial(self,n):
        return (*super().initial(n),self.contacts.weight.new_zeros(n,WIDTH))

    def forward(self,contacts,tokens,state):
        memory,delay,owner,level,retained=state
        active=speakers(tokens,owner)
        clear=tokens.eq(0).unsqueeze(-1)
        writes=((active>0.) & (tokens>=8)).unsqueeze(-1)
        front=self.contacts(book_cell.norm(contacts)).float()
        old=torch.cat((delay[:,None],front[:,:-1]),1).masked_fill(clear,0.)
        mixed=front+self.lag.sigmoid()*(old-front)
        candidate,rate=self.update(mixed).float().chunk(2,-1)
        rate=rate.sigmoid()*writes
        retain=(1.-rate).masked_fill(clear,0.)
        incoming=candidate.tanh()*rate
        trace=book_cell.scan(retain,incoming,memory,self.fast)
        # 1 means "owner begins", 2 means "assistant begins", 3 ends a turn.
        # Unlabelled prose streams have no request and remain at zero.
        start=tokens.eq(1).unsqueeze(-1)
        producing=(tokens.ge(8)&active.eq(0.)).unsqueeze(-1)
        carry=torch.where(producing,self.decay,1.).float().masked_fill(start|clear,0.)
        available=book_cell.scan(carry,start.float(),level,self.fast)
        read=(1.+self.attend(front).float().tanh())*trace
        read=read*available*(active==0.).unsqueeze(-1)
        out=self.send(read).float()
        ratio=RATES[self.speed]*writes.float()
        keep=(1.-ratio).masked_fill(start|clear,0.).expand_as(front).contiguous()
        extra=book_cell.scan(keep,ratio*front.tanh(),retained,self.fast)
        self.tap(extra*(available>0.)*(active==0.).unsqueeze(-1))
        new=(trace[:,-1].contiguous(),front[:,-1].contiguous(),active[:,-1:].contiguous(),
             available[:,-1].contiguous(),extra[:,-1].contiguous())
        return out,new


def inherited(tail):
    return (*tail[:-2],tail[-2][:-1],tail[-1])


def extend(original):
    with torch.random.fork_rng(devices=[]):
        return Sum(original).to(original.contacts.weight.device)


def adjust(projection,x,read):
    assert read.shape==(*x.shape[:-1],WIDTH)
    def rms(t):return (t.square().mean(-1,keepdim=True)+1.e-5).sqrt()
    value=read.float()
    extra=projection(value/rms(value)).float().tanh()
    return x+AMPLITUDE*rms(x)*extra


@contextmanager
def routed(net,arm,cut=False):
    assert arm in ARMS
    goal=net.writer.goal
    original=goal.speed
    captured=[]
    def listen(layer,args):
        assert not captured and len(args)==1
        captured.append(args[0])
    def add(layer,args):
        x,memory,reset=args
        activity=captured.pop()
        influence=adjust(net.returning,x,activity)
        return (x if cut else influence),memory,reset
    one=goal.tap.register_forward_pre_hook(listen)
    two=net.writer.base.layers[-1].register_forward_pre_hook(add)
    goal.speed=arm
    try:
        yield
        assert not captured
    finally:
        one.remove()
        two.remove()
        goal.speed=original


def packet(i,j,lex,s,device,arm):
    return practice.packet(i,j,lex,s,device,PRIOR[ARMS.index(arm)])


def check_manifest(rows,i,arm):
    practice.check_manifest(rows,i,PRIOR[ARMS.index(arm)])


def step(net,part,opt,data,j,arm):
    with routed(net,arm):
        entry=common.step(net,part,opt,data,j,identity=j==1)
    norm=net.returning.weight.grad.norm()
    assert torch.isfinite(norm)and float(norm)>0.
    entry.update(return_grad=float(norm),return_norm=float(net.returning.weight.norm().detach()))
    return entry
