from pathlib import Path
import sys
from unittest import TestCase
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from book_cell import make
from north_prob import score_batch,trace,total
from north_prob_scores import sumlog,analyse
from north_cases import FAMILIES


class Probabilities(TestCase):
    def test_tokens(self):
        self.assertEqual(trace([[7],[10],[90]],[["end",[8,99]],["control",[11]],["end",[9]]]),
                         [0,1,7,3,2,8,99,3,1,10,3,2,11,1,90,3,2])

    def test_recurrent(self):
        torch.set_num_threads(1)
        torch.manual_seed(22411)
        m=make("echocharge",fast=False)
        rows=[dict(forms=[[[44,82,3],[81,3]],[[39,800,7,3]]],task="count",world=j,
                   side=j,history=h,earlier=False,last=("end",[22])) for j,h in enumerate([
                  [0,1,921,19,3,2],[0,1,92,501,3,2,33,800,3,1,93,3,2]])]
        result=score_batch(m,rows)
        for row,out in zip(rows,result,strict=True):
            for forms,scores in zip(row["forms"],out["scores"],strict=True):
                for opt,score in zip(forms,scores,strict=True):
                    inp=torch.tensor(row["history"]+opt[:-1])[None]
                    logits,_=m(inp)
                    logp=logits[0,-len(opt):].double().log_softmax(-1)
                    alt=sum(logp[i,j].item() for i,j in enumerate(opt))
                    self.assertAlmostEqual(alt,score,places=4)
                self.assertAlmostEqual(total(scores),sumlog(scores))

    def test_sign_alone_not_enough(self):
        mock=[dict(task=f,world=j,side=k,earlier=False,mismatch=False,
                   scores=[[-1 if k==0 else -2]*n,[-4]*n])
              for i,f in enumerate(FAMILIES[:8]) for n in [1+int(i<2)] for j in range(32) for k in range(2)]
        for r in analyse("x",mock):
            self.assertEqual(r["positive"],32)
            self.assertEqual(r["both"],0)
            self.assertFalse(r["criterion"])
