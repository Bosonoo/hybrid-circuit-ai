"""An exact counterexample to the unrestricted causal claim in WAKEWIRE."""
from fractions import Fraction as F
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import secondwire as s
from wakewire_opt import opt


def counter(reverse=False):
    outcomes={}
    for k in sorted((2,3,4),reverse=reverse):
        b=3 if k>=3 else 0
        excess=sum(s.cost(k,b).values())-(2*k*(k-1)-s.w.third(k,k))
        assert excess==s.candidate(k,b)
        outcomes[k]=excess
    q=F(1,5)
    stop=16*2*q-12*(1-(1-q)**2)
    miss=4*(1-q)**2
    assert miss>stop==F(52,25)
    assert outcomes=={2:0,3:4,4:8}
    alt=(1-q)**2*outcomes[2]+2*q*(1-q)*outcomes[3]+q**2*outcomes[4]
    assert alt==F(40,25)
    _,_,earlier,cost,_=opt(4,q)
    assert cost==q*q*stop+2*q*q*(1-q)*4*q
    gain=q*q*(stop-alt)
    assert gain==F(12,625)
    print("old loss",cost,"smaller loss",cost-gain,"improvement",gain)
    print("order three",earlier,"achieved",earlier+gain)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    counter()
    counter(True)
