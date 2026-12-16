"""R3XC. Clocks for a moving signal on fixed conductances between events."""
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))

# All lengths are in 1/3000 of one reference interval. The integer
# representation avoids loss of phase during sample-rate changes.
CYCLE=3000
SCHEDULE={str(10*n):[CYCLE//n]*n for n in (1,3,5,10)}
SCHEDULE["uneven"]=[13,233,1291,578,885]
LAWS=("samples","scalar","counter","continuous")
assert all(sum(v)==CYCLE for v in SCHEDULE.values())


class Clock:
    """Double precision between discrete events. No change to link writing.

    The counter law includes one phase in the state. The other three
    variants do not consume that phase. No schedule index goes to a unit.
    """
    def __init__(self,law,w,rate,signal,phase=0):
        assert law in LAWS and 0<=phase<CYCLE
        self.law=law
        self.phase=phase
        self.rate=rate.double().unsqueeze(-1)
        self.links=w.double()
        self.sent=self.links.sum(-1).unsqueeze(-2)
        self.q=signal.double()
        self.rowq=self.q.ndim==3
        if self.rowq:
            self.q=self.q.unsqueeze(-2)
        self.scale={}

    def one(self,v,k):
        return v+k*(v @ self.links-v*self.sent)

    def step(self,span):
        assert type(span) is int and 0<span<=CYCLE
        if self.law=="samples":
            self.q=self.one(self.q,self.rate)
        elif self.law=="counter":
            self.phase+=span
            if self.phase>=CYCLE:
                self.q=self.one(self.q,self.rate)
                self.phase-=CYCLE
        elif self.law=="scalar":
            if span not in self.scale:
                self.scale[span]=-torch.expm1(torch.log1p(-self.rate)*(span/CYCLE))
            self.q=self.one(self.q,self.scale[span])
        else:
            self.q=integrate(self,span/CYCLE)

    def value(self):
        return self.q.squeeze(-2) if self.rowq else self.q


def integrate(clock,dt):
    # P = I + rate*(W-diag(W*1)). A Poisson mixture of P^j produces
    # exp(dt*(P-I)). Missing tail for dt<=1 is below 1e-15.
    import math
    v=clock.q
    a=math.exp(-dt)
    z=v*a
    for j in range(1,21):
        v=clock.one(v,clock.rate)
        a*=dt/j
        z=z.add(v,alpha=a)
        if a<1.e-17:
            break
    return z


def sample(clock,interval,schedules):
    for _ in range(interval):
        for dt in schedules:
            clock.step(dt)
        assert clock.phase==0
        yield clock.value()


def selftest():
    # Independent direct exponential, leaving mass on a sink and a cycle.
    gen=torch.Generator().manual_seed(58731)
    w=torch.rand(3,4,8,8,generator=gen,dtype=torch.float64)
    w=w/w.sum(-1,keepdim=True)
    w[:,:,0]=0.
    v=torch.rand(3,4,8,generator=gen,dtype=torch.float64)
    v/=v.sum(-1,keepdim=True)
    r=torch.rand(3,1,1,generator=gen,dtype=torch.float64)
    q=(w-torch.diag_embed(w.sum(-1)))*r.unsqueeze(-1)
    goal=(v.unsqueeze(-2) @ torch.matrix_exp(q)).squeeze(-2)
    for schedule in SCHEDULE.values():
        case=Clock("continuous",w,r,v)
        ref=next(sample(case,1,schedule))
        assert (ref-goal).abs().max()<1.e-12
        case=Clock("counter",w,r,v)
        ref=next(sample(case,1,schedule))
        assert (ref-(v+(v.unsqueeze(-2) @ q).squeeze(-2))).abs().max()<1.e-12
        assert (ref.sum(-1)-1.).abs().max()<1.e-12
    print("matrix exponential and elapsed phase checked")
