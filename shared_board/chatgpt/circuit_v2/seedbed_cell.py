"""SEEDBED. Frozen feedback to candidate logits in a temporary branch only."""
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from followspotlive_cell import Pulse,Clock,torch
from sparekey_live import Talk
from switchplate_say import recent,freeze
from seafold_read import N
from seedbed_cases import LIMIT,ARMS


class Local(Pulse):
    def __init__(self,writer):
        self.depth=12
        self.current=torch.zeros(N,1,640)
        self.v=torch.zeros(N,640)
        Clock.__init__(self,writer,"cpu")
        assert self.buf.shape==(12,28357)


def speaker(net,lex,s):
    return Talk(SimpleNamespace(net=net,lex=lex,surface=s,arm="focus",
             clock=Local(net.writer),allowed=torch.tensor(lex.legal,dtype=torch.bool)),"both")


def uniforms(i,q):
    # Opposed requests see the very same number at each step.
    gen=torch.Generator(device="cpu").manual_seed(330733+(31*i+q)*337)
    return torch.rand((LIMIT,N//4),generator=gen,dtype=torch.float64).repeat_interleave(4,1)


def traces(first,heard):
    result=[]
    for ids,avoid in zip(first,heard,strict=True):
        marks={}
        for k in range(2,len(ids)):
            v=ids[k]
            if v==3:break
            if v>=8 and v not in avoid:marks.setdefault(tuple(ids[k-2:k]),set()).add(v)
        result.append(marks)
    return result


def dull(z,paths,marks):
    result=z.clone()
    hit=[]
    for r,(h,memory)in enumerate(zip(paths,marks,strict=True)):
        penalized=memory.get(tuple(h[-2:]),set())
        if penalized:result[r,sorted(penalized)]-=2.
        hit.append(int(z[r].argmax().item()in penalized))
    return result,hit


def choose(z,temperature,u):
    # Double precision inverse CDF using one uniform per active slot.
    cumulative=(z.double()/temperature).softmax(1).cumsum(1)
    which=torch.searchsorted(cumulative,(u*cumulative[:,-1])[:,None].contiguous(),right=True)
    chosen=which[:,0].clamp_max(z.shape[1]-1)
    assert torch.gather(z,1,chosen[:,None]).isfinite().all()
    return chosen


@torch.no_grad()
def receive(t,lines,prev):
    body,bank,past=prev
    ck=t.clock
    net=t.net
    ck.current.zero_()
    _,state=ck.advance([[1,*t.lex.ids(s),3]for s in lines],body)
    features=t.surface.lines(lines)
    record=t.signals(net,net.threader,bank,features,past)
    after,(signals,mode),_,kept,prime,_,_,telemetry=record
    drive=t.drive(signals,features,telemetry)
    ck.current.copy_(drive[:,None])
    ck.x.fill_(2)
    res=ck.one()
    ck.ticks+=1
    assert prime is not None
    return tuple(x.clone()for x in (res[:,:4096],res[:,4096:],ck.v,signals,mode,drive,prime,after,kept))


@torch.no_grad()
def generate(t,snap,arm,u,marks=None):
    assert arm in ARMS and (arm=="contrast")==bool(marks)
    ck=t.clock
    raw,state,v,signals,mode,drive,prime,_,_=snap
    ck.buf.copy_(state)
    ck.v.copy_(v)
    last=torch.full((N,),2,dtype=torch.long)
    trace=raw.new_zeros(N,15)
    live=torch.ones(N,dtype=torch.bool)
    paths=[[]for _ in range(N)];attempts=[[]for _ in range(N)]
    loss=torch.zeros(N,dtype=torch.float64)
    discouraged=torch.zeros(N,dtype=torch.long)
    altered=torch.zeros_like(discouraged)
    for k in range(LIMIT):
        z,b,m=recent.advance(t.net,ck.v,raw,last,signals,mode,trace)
        if k==0:
            b=b+prime
            z=recent.project(t.net.relay,b,raw,signals)
            m=b.softmax(1)[:,2:]
        assert torch.isfinite(z).all()
        trace=torch.where(live[:,None],m,trace)
        unmasked=z.argmax(1)
        base=z.masked_fill(~t.allowed,-torch.inf)
        score=base
        if arm=="contrast":
            score,hits=dull(base,paths,marks)
            discouraged+=torch.tensor(hits)*live
        if arm=="held":tok=base.argmax(1)
        else:tok=choose(score,1.15 if arm=="hot"else .9,u[k])
        if arm=="contrast":altered+=(choose(base,.9,u[k])!=tok)&live
        assert t.allowed[tok].all()
        loss-=base.double().log_softmax(1).gather(1,tok[:,None])[:,0]*live
        for r in live.nonzero().flatten().tolist():
            paths[r].append(tok[r].item())
            attempts[r].append(unmasked[r].item())
        ck.x[:,0].copy_(tok)
        ck.current.copy_((drive*(tok.ge(8)&live)[:,None]).unsqueeze(1))
        res=ck.one()
        state=torch.where(live[:,None],res[:,4096:],state)
        ck.buf.copy_(state)
        raw=res[:,:4096]
        live&=tok!=3
        last=tok
        trace=trace*live[:,None]
        ck.ticks+=1
        if not live.any():break
    assert state.isfinite().all()
    return dict(ids=paths,attempts=attempts,hits=discouraged.tolist(),changed=altered.tolist(),
                loss=loss.tolist(),tail=freeze(state),ticks=k+1)


def verify(base,answer,snap):
    def ids(x):return [[k for k in r if k>=0]for r in x]
    assert answer["marker"]==freeze(snap[1])
    assert answer["drive"]==freeze(snap[5])and answer["bank"]==freeze(snap[-2])
    assert answer["signals"]==freeze(snap[3])
    assert base["tail"]==answer["tape"]["end"]
    assert base["ids"]==ids(answer["tape"]["ids"])and base["attempts"]==ids(answer["attempt"])
