"""Incremental writer parity, state shape and sealed story scoring."""
from pathlib import Path
import torch
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scriptorium_engine as engine
import scriptorium_run as run
from scriptorium_cases import audit,cases,PANEL
from scriptorium_cell import Writer
from scriptorium_fit import parent


def reply(text):
    return dict(text=text,ids=[12]*len(text.split()),reason="end",blocked=0)


def dummy(j,d,p):
    who=("Ada","Tim")[d]
    row=cases(p)[j]
    first=who+" the "+row["job"]+" found a "+row["item"]+"."
    answer=dict(name=reply(who),job=reply(row["job"]),object=reply(row["item"]))
    middle=" ".join("q"+str(j) for j in range(1201))
    # Lexical scoring counts alphabetic runs only. Repeated runs should fail.
    answer["story"]=reply(first+" "+middle+" "+first)
    if run.carry(p):
        answer["opening"]=reply(first)
    return answer


class Check(unittest.TestCase):
    def test_panels(self):
        for p in PANEL:
            books=[[dummy(j,d,p) for j in range(12)] for d in run.DRAWS]
            items,s=audit(p,books)
            self.assertEqual((s["long_done"],s["valid"],s["late"],s["role"]),(24,24,24,24))
            self.assertEqual((s["varied"],s["gate"],s["strict"]),(0,0,0))
            a,b=[run.rolls(1,p,d) for d in (0,1)]
            self.assertTrue(torch.equal(a[64:],b[64:]))
            self.assertEqual(torch.equal(a[:64],b[:64]),run.carry(p))

    @torch.inference_mode()
    def test_match(self):
        for a in ("barebriefbase","bareequalres"):
            base=parent.network(a,False)
            net=Writer(base,"early",False)
            x=torch.randint(8,3000,(12,10))
            x[:,0]=0
            x[:,1]=1
            x[:,4]=3
            x[:,5]=2
            y,old=base(x)
            z,s=net(x)
            self.assertTrue(torch.equal(y,z))
            self.assertTrue(torch.equal(engine.encode(old),engine.encode(s[:-1])))
            self.assertGreater(int(s[-1][0].count_nonzero()),0)
            wrap=engine.Transition(net,"cpu",lambda _:None)
            raw,state=wrap(x)
            self.assertEqual(wrap.test["exact"],216)
            q=None
            for j in range(x.size(1)):
                result,q=net(x[:,j:j+1].contiguous(),q)
                self.assertTrue(torch.equal(result[:,0],raw[:,j]))
            self.assertTrue(torch.equal(engine.encode(state),engine.encode(q)))
            frozen=engine.encode(state).clone()
            after,v=wrap(x[:,:1],state)
            wrap(x[:,1:])
            again,t=wrap(x[:,:1],state)
            self.assertTrue(torch.equal(frozen,engine.encode(state)))
            self.assertTrue(torch.equal(after,again))
            self.assertTrue(torch.equal(engine.encode(t),engine.encode(v)))


if __name__=="__main__":
    torch.manual_seed(3)
    torch.set_num_threads(1)
    unittest.main()
