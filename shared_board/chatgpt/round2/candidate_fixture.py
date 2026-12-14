"""B1 equivalence check on fabricated weights only. No outcome measurements."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from candidate_model import (Mouse,Circuit,MouseStream,Desk,encode,unpack,WORK,fingerprint)
from project import Spoken
from lessons import load_json
from activity import adjustment
from train import setup
from paper import step

@torch.inference_mode()
def synthetic(name,c):
    torch.manual_seed(313111)
    base=Mouse(name[0],c,57).eval()
    net= Circuit(name[0],c,57).eval()
    assert fingerprint(base,c)==fingerprint(net,c)
    agent=MouseStream(base,c)
    system=Desk(*unpack(encode(name,net,c)))
    prior=base.start(1)
    hand=torch.tensor([[45.,23.]])
    for i,text in enumerate(("ABC DEF?", "DEF GHI ABC.", "ABC.")):
        rgb=torch.rand(1,128,128,3) if i!=1 else None
        a,_=agent.observe([text],prior,rgb)
        b=system.hear(text,rgb)
        assert agent.generate(a)[0][0]==b[0]
        prior=a.state
        snapshot=system.snapshot()
        system.restore(snapshot)
        for k in range(3):
            u,v,p,prior=agent.advance(hand,prior,rgb)
            xy,contact=system.tick(hand,rgb)
            assert torch.equal(contact,p>0) and torch.equal(xy,step(hand,u,v))
            hand=xy
            for key in prior._fields:
                assert torch.equal(getattr(prior,key),getattr(system.state,key)),key
        assert system.state.gram.abs().sum()>0
    s=system.state
    d0=system.network.net.slow.clone()
    expected,_=adjustment(s.gram[0],s.coactivity[0],s.matrix[0],None)
    em,info=system.network.net.sleep(s)
    assert torch.equal(d0+expected.float(),system.network.net.slow)
    assert info["sums"]==12288 and not em.coactivity.any() and not em.gram.any() and not em.matrix.any()
    print(name,"same weights and behaviour, extra trace state",info["sums"])
if __name__=="__main__":
    setup("cpu")
    c=Spoken(load_json(WORK/"practice.json"))
    for n in ("C1","G1"):
        synthetic(n,c)
