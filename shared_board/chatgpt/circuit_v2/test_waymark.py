"""Policy-free splits and miniature train and scoring checks."""
import unittest
import random
import torch
import numpy as np

from waymark_lessons import pair,newrows,ANSWER,CODE,OFFSET
from waymark_tune import interrupt,teach,cost
from waymark_cases import fingerprint,grade,visits
from waymark_pack import exclusions
from carry_run import gap,substitute,batch
from carry_scores import scored
from carry_cases import cases,N


class Changes(unittest.TestCase):
    def test_object_swaps(self):
        held={v[-1] for v in cases()}
        rows=exclusions()
        generator=random.Random(193)
        self.assertEqual(len(rows),129)
        for _ in range(400):
            kind,p=pair(generator)
            self.assertEqual(len(p),2)
            self.assertNotEqual(p[0][3],p[1][3])
            self.assertEqual(p[0][2],p[1][2])
            self.assertEqual(*[q.replace(word,"{}") for q,_,_,word,_ in p])
            for q,a,f,target,mask in p:
                self.assertNotIn(target,held)
                self.assertNotIn(q,rows)
                self.assertNotIn(f,rows)

    def test_pack_mask(self):
        rng=random.Random(431)
        def encode(s):
            return tuple(range(8,8+len(s.split())))
        for _ in range(48):
            group,twins,blocks=newrows(rng,encode)
            for tokens,record in zip(blocks,twins,strict=True):
                a=np.asarray(tokens)
                self.assertEqual(a[OFFSET-1]&CODE,3)
                self.assertEqual(a[OFFSET],1)
                self.assertEqual(bool(np.any(a[:OFFSET]&ANSWER)),record[-1])
                self.assertEqual(int(np.sum((a[OFFSET:]&ANSWER)>0)),2)
                self.assertEqual(a[OFFSET-2]&CODE,encode(record[1])[-1])

    def test_masks_in_state_and_gradient(self):
        bank=torch.randn(16,6144,requires_grad=True)
        owner=torch.zeros(16,1)
        t=torch.ones(16,5,requires_grad=True)
        prior=((t,t),)*6+((bank,owner),)
        altered=interrupt(prior,1)
        self.assertIs(altered[-1],prior[-1])
        altered[3][1].sum().backward()
        self.assertEqual(t.grad[:,0].tolist(),[1,1,0,0,1,1,0,0]+[1]*8)
        self.assertTrue(torch.equal(prior[1][0],torch.ones_like(t)))
        self.assertTrue(torch.equal(interrupt(prior,0)[2][1][8:],t[8:]))

    def test_evaluation_contrast(self):
        z=torch.arange(N).float()[:,None].repeat(1,6144)
        before=((torch.zeros(N,2),),(z,torch.zeros(N,1)))
        other=substitute(before)
        self.assertEqual(gap(before),[1.]*(N//2))
        self.assertIs(other[0],before[0])
        self.assertTrue(torch.equal(substitute(other)[1][0],z))
        self.assertFalse(substitute(before,True)[1][0].any())
        self.assertTrue(torch.equal(batch([[0,1],[0,4,2]],True),torch.tensor([[0,0,1],[0,4,2]])))
        vals=dict(logp=[[-1,-2],[-4,-4.5]],delta=.75,pair=0,mode="live",lag=96,
                  answers=[dict(exact=0,ended=1,digest="")]*2,other=0.,links=1.)
        m=scored(vals)
        self.assertEqual((m["exact"],m["rank"],m["both_preferred"]),(0,1,1))

    def test_frozen_prompts(self):
        self.assertEqual(len(list(visits())),12)
        self.assertEqual(len(fingerprint()),64)
        for i,r in visits():
            self.assertEqual(grade(i,1,r[1][1],True),1)
            self.assertEqual(grade(i,1,r[1][1],False),0)
        self.assertFalse(grade(1,0,"mirror",True))
        self.assertTrue(grade(1,0,"A mirror told its own story.",True))

    def test_supervision_only(self):
        class Dummy:
            def __call__(self,t,state=None):
                assert t.max()<4096
                last=torch.zeros(len(t),1) if state is None else state
                return t.float().unsqueeze(-1),last
        t=torch.zeros(16,129,dtype=torch.int32)
        t[:,15]=7
        trained=t.clone()
        trained[:,15]|=ANSWER
        for value in (t,trained):
            self.assertEqual(tuple(teach(Dummy(),value,"chapterbase",1).shape),(16,128,1))
        self.assertTrue(torch.equal(teach(Dummy(),t,"chapterbase",1),teach(Dummy(),trained,"chapterbase",1)))
        scores=torch.zeros(16,128,9)
        t[:,13]|=ANSWER
        t[:8,83]|=ANSWER
        loss,_,_=cost(scores,t)
        self.assertAlmostEqual(loss.item(),float(np.log(9)),places=5)
