"""WORDTRACE. Preserve all ordinary charges. Test boundary, mixing and source attribution."""
import os
import sys
from pathlib import Path
import unittest
import re
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from wordtrace_run import (inspect_case,attributed,Tap,hear,MODELS,VARIANTS,definitions,
       PANELS,create,listen,batches,code,controls,EPS,replace,Stream,Turn,ROWS,SITES,VALUE)
from wholeword_course import open_body
from wholeword_cell import Region

ROOT=Path(os.environ["CIRCUIT_V2_HOME"])


class TestCharge(unittest.TestCase):
    def test_exams(self):
        cases,_,_=definitions(ROOT)
        for name in PANELS:
            for r in cases[name]:
                q=[k for k,s in enumerate(r["turns"]) for w in re.findall("[A-Za-z]+",s) if w==r["target"]]
                assert len(q)==1 and q[0] in (0,1),(name,q)
        assert sum(len(cases[key]) for key in PANELS)==408

    @torch.inference_mode()
    def test_equivalence(self):
        body,port,_=open_body(ROOT,MODELS[1],1)
        nets={k:Region(k) for k in VARIANTS}
        a,_,_=definitions(ROOT)
        sample=a["change"][:8]
        old={}
        states=[]
        traces=[]
        for n,turn in enumerate(zip(*(x["turns"] for x in sample),strict=True)):
            lines=batches(turn)
            earlier,normal=listen(body.net,port,nets,lines,old,n==3)
            head,old,t=hear(body.net,port,nets,lines,old,n==3)
            assert torch.equal(earlier,head)
            for k in nets:
                assert code(normal[k,"live"])==code(old[k])
            states.append(old)
            traces.append(t)
        for k in nets:
            z=[h[k] for h in states]
            q=[h[k] for h in traces]
            cash,credit,e=attributed(q,z)
            for j,c in enumerate(sample):
                record=inspect_case(c,j,cash,credit,e)
                assert 0<=record["read"]<=1. and e<EPS
            same=replace(z[-1],z[-1].bank,q[-1].query)
            assert torch.equal(same.active,z[-1].active)
            r=controls(z,q,z[-2],q[-2])
            assert r["ordinary"].parent is r["joint"].parent
            assert r["query"].bank is r["ordinary"].bank
            assert r["before"].bank is z[-2].bank
            assert r["gate"].opening is z[-2].opening
            bogus=z[-1]._replace(bank=z[-1].bank+.001)
            with self.assertRaises(AssertionError):
                attributed(q,z[:-1]+[bogus])

    def test_mixing(self):
        # Two half writes. A tie flag must not turn into an exclusive choice.
        e=torch.zeros(1,SITES,ROWS)
        e[0,0]=.5
        e[0,0,1:]=0.
        mix=torch.tensor([[.25,.25]+[0.]*(2*SITES-2)],dtype=torch.float64)
        # The examiner checks for target-mode ties and unused bank mass
        # independently from direct reconstruction.
        x=dict(turns=["A wug","Where now"],target="A")
        atom=torch.cat((e,torch.zeros_like(e)),1)
        s=inspect_case(x,0,(e,atom),mix,0.)
        assert s["border"] and not s["available"] and s["tie"] and s["unused"]==.5
        assert not s["dominates"]


if __name__=="__main__":
    unittest.main()
