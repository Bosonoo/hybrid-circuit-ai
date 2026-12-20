"""Structural tests. No private data or network connection."""
import unittest
import torch
from book_train import setup
from book_cell import Rail,VOCAB
from book_residual import Residual
from typecase_cell import Typecase,SLOTS,WIDTH,letters
from typecase_cases import fresh,verify,subjects
from typecase_train import exercise,optimizer,parity
from book_stream import ANSWER


class Example:
    def decode(self,ids):
        return {9:" fu",7:" ",6:"u"}.get(ids[0],"a")

    def encode(self,word):
        return type("Simple",(),dict(ids={"fu":[0,6],"":[],"a":[1]}[word]))


def make():
    b=Rail("small",False)
    return {k:Typecase(b,letters(Example(),k=="aligned")) for k in ("raw","aligned")}


class TypecaseTests(unittest.TestCase):
    def setUp(self):
        setup("cpu",1)

    def test_deck(self):
        self.assertEqual(verify(),"bf7b661facca6ddcd4b87803d153e7248b4791ac9cc4a2fb8eb9b51231364c1d")
        self.assertEqual(len({(r["q"],r["page"]) for r in fresh()}),520)
        self.assertEqual(sum(len(name)>7 for _,name,_ in subjects()),32)

    def test_individual_contacts(self):
        cases=make()
        self.assertEqual(cases["aligned"].lookup[17],(8,14))
        self.assertEqual(cases["aligned"].lookup[15],())
        self.assertEqual(cases["raw"].lookup[17],(17,))
        self.assertEqual(cases["aligned"].lookup[16],(16,))

    def test_pages_end_at_boundary(self):
        net=make()["aligned"]
        x=torch.tensor([[0,1,17,3,2,4,7,17,7,5,8,14,3,1,17,3]])
        prior=net.initial(1)[-1]
        idx,light,age,held=net.trace(x,prior)
        self.assertEqual(idx.tolist(),[8,9,10,11])
        self.assertEqual(age.tolist(),[0,0,1,2])
        self.assertTrue(torch.equal(light[1,:2],net.grid[[8,14]]))
        self.assertTrue(all(t.count_nonzero()==0 for t in prior+held))
        self.assertEqual(net.trace(torch.tensor([[4,7,7,5,17,3]]),prior)[0].numel(),0)

    def test_bounded_overflow(self):
        net=make()["raw"]
        x=torch.tensor([[7,*range(20,58),7,5]])
        _,rows,_,after=net.trace(x,net.initial(1)[-1])
        self.assertTrue(torch.equal(rows[-1],net.grid[58-SLOTS:58]))
        self.assertEqual(after[0].shape,(1,SLOTS*WIDTH))

    def test_circuit_parity(self):
        parity(make(),torch.tensor([[0,1,85,3,2,4,7,17,7,5,14,3]]))

    def test_gru_parity(self):
        net=Typecase(Residual("small"),letters(Example(),True))
        parity({"aligned":net},torch.tensor([[0,1,85,3,2,4,7,17,7,5,14,3]]))

    def test_gradient(self):
        nets=make()
        opts={k:optimizer(net.head) for k,net in nets.items()}
        batch=torch.tensor([[0,1,25,3,2,4,7,17,7,5|ANSWER,8|ANSWER,14|ANSWER,3|ANSWER]])
        for k in (1,2,3):
            report=exercise(nets,opts,batch,k)
        self.assertTrue(all(q["n"]==4 for q in report.values()))
        self.assertFalse(any(p.grad is not None for p in nets["raw"].body.parameters()))
        self.assertNotEqual(report["aligned"]["state"],report["raw"]["state"])


if __name__=="__main__":
    unittest.main()
