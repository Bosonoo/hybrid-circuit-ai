"""Independent packet tests and a serial reconstruction without fitting."""
import unittest
from pathlib import Path
import torch

from inlay_cases import FAMILIES,TICKS,prompts,marker,answer,passage
from inlay_run import fork,copy_state,grade
from book_reply import Reader
from book_cell import make
from book_mix import ROOT


class Checks(unittest.TestCase):
    def test_prompts(self):
        self.assertEqual(marker(),"fc0bab6b102b4e3bc21d9ac0bb2e55197a1195abbf431639b63e94eed8efa0c9")
        for i,(_,_,x,y) in enumerate(FAMILIES):
            a,b=prompts(i,0),prompts(i,1)
            self.assertEqual(a[1],b[1])
            self.assertEqual(a[0].replace(x,"###").replace(y,x).replace("###",y),b[0])
            self.assertFalse(any(s in t for row in a[1] for t in row for s in (x,y)))
        self.assertFalse(answer(" Liam","limit","tell","Lia"))
        self.assertTrue(answer(" Lia had","limit","tell","Lia"))
        self.assertFalse(answer("Lia.","limit","follow","Lia"))
        self.assertFalse(answer("Lia goes","end","follow","Lia"))
        self.assertTrue(answer("Lia.","end","follow","Lia"))

    def test_equal_contacts(self):
        if not (ROOT/"alphabet.json").is_file():
            self.skipTest("private vocabulary missing")
        from tokenizers import Tokenizer
        c=Tokenizer.from_file(str(ROOT/"alphabet.json"))
        self.assertGreaterEqual(len(c.encode(passage()).ids),max(TICKS))
        for i,(_,_,x,y) in enumerate(FAMILIES):
            for prefix in (""," "):
                lengths=[len(c.encode(prefix+s).ids) for s in (x,y)]
                if i<8:
                    self.assertEqual(lengths,[1,1])
                else:
                    self.assertGreaterEqual(min(lengths),2)
            self.assertEqual(len(c.encode(prompts(i,0)[0]).ids),len(c.encode(prompts(i,1)[0]).ids))

    def test_banks(self):
        s=((torch.arange(4),),(torch.randn(4,6144),torch.rand(4,1)))
        t=fork(copy_state(s),True)
        self.assertTrue(torch.equal(t[0][0],s[0][0]))
        self.assertTrue(torch.equal(t[-1][1],s[-1][1]))
        self.assertTrue(torch.equal(t[-1][0],s[-1][0][[1,0,3,2]]))

    @torch.inference_mode()
    def test_scores(self):
        from types import SimpleNamespace
        torch.manual_seed(133)
        net=make("rivet","small",False).eval()
        inputs=torch.tensor([[0,1,8,91,3,2],[0,1,3000,800,3,2]])
        logits,state=net(inputs)
        opts=[[8,20],[9,21,3],[9],[2121,10]]
        actual=grade(SimpleNamespace(net=net),logits[:,-1],state,opts)
        for j,target in enumerate(opts):
            p=torch.tensor([inputs[j//2].tolist()+target[:-1]])
            pred=net(p)[0][0,-len(target):].double().log_softmax(-1)
            score=float(pred[torch.arange(len(target)),target].sum())
            self.assertAlmostEqual(actual[j//2][j%2],score,places=4)
