"""TANDEM. Test prompt timing, masking, self-issued stops, holds and continuation."""
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tandem_read as r
from tandem_read import torch,methods,pin,fingerprint,Writer


class Fake:
    legal=[j>=8 or j==3 for j in range(4096)]
    def ids(self,s):return tuple(8+ord(c)for c in s)


class Script(Writer):
    def __init__(self):
        super().__init__(SimpleNamespace(embedding=SimpleNamespace(weight=torch.empty(1))),Fake())
    def step(self,symbol,active,state):
        prior=[[]for _ in active]if state is None else [x.copy()for x in state]
        lead=torch.zeros(len(symbol),4096)
        for i,a in enumerate(symbol):
            if active[i]:prior[i].append(int(a))
            j=(3 if i==0 or i==1 and a!=2 else 8+i)
            lead[i,j]=5
            if i==1:lead[i,1]=8
        return lead,prior


@torch.no_grad()
def ragged(m):
    # Agree with the dense computation on each stream after interleaved inactive periods.
    u=Fake()
    author=Writer(m,u)
    lines=["A","B test","xyz"]
    signals=([0,1,73,3,2],[0,1,*u.ids(lines[1]),3,2],[0,1,*u.ids(lines[2]),3,2])
    assert signals[0]==[0,1,*u.ids(lines[0]),3,2]
    old=r.LIMIT
    try:
        r.LIMIT=5
        entry,state=author.speak(lines)
        previous=fingerprint(state)
        for _ in range(2):
            reply,tail=author.speak(lines,state)
            assert previous==fingerprint(state)
            assert pin(reply)!=pin(entry)or fingerprint(tail)!=previous
            for j,first in enumerate(signals):
                history=list(first)
                for k,answer in enumerate((entry[j],reply[j])):
                    if k:history.extend(first[1:])
                    for t,y in zip(answer["proposed"],answer["output"],strict=True):
                        x=torch.tensor([history])
                        hidden=m.sense(x)[0]
                        logits=methods.F.linear(hidden[0,-1],m.embedding.weight)
                        assert t==logits.argmax().item()
                        assert y==logits.masked_fill(~author.mask,-torch.inf).argmax().item()
                        history.append(y)
    finally:r.LIMIT=old


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    lines=["x","abc","longer"]
    control=Script()
    event,state=control.speak(lines)
    assert [len(x["output"])for x in event]==[1,2,128]
    assert event[1]["proposed"]==[1,1]and event[1]["output"]==[9,3]
    for i,seq in enumerate(state):
        assert seq==[0,1,*control.lex.ids(lines[i]),3,2,*event[i]["output"]]
    for arm in methods.FAMILIES:ragged(methods.make(1,arm,"small").eval())
    print("TANDEM held streams, greedy decisions, stop, truncation and branch state passed")
