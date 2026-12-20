import copy
import unittest
import numpy as np
import torch

from district_world import vision,Scene,practice,panel,pool,proof,BATCH,DEVELOP
from district_cell import ARMS,build,size,N
from district_run import INPUTS,setup,update
from district_eval import grade,rollout,totals


class DistrictTests(unittest.TestCase):
    def setUp(self):
        setup("cpu",1)

    def test_assignments_and_commitments(self):
        for more in (False,True):
            ordinary,held=[set(map(tuple,pool(more,d))) for d in (False,True)]
            self.assertTrue(ordinary and held and ordinary.isdisjoint(held))
            old=set(np.asarray(list(ordinary)).flatten())
            self.assertEqual(old,set(range(6 if more else 4)))
        for k in DEVELOP:
            self.assertEqual(proof(panel(k)),INPUTS[k])

    def test_contacts(self):
        counts=[size(build(name,1)) for name in ARMS]
        self.assertTrue(all(n==counts[0] for n in counts[:4]))
        self.assertLess(abs(counts[-1]/counts[0]-1),.05)
        for name in ARMS[:-1]:
            net=build(name,1)
            for j,row in enumerate(net.edge):
                diff=(row//N-j//N)%4
                counts=(int((diff==0).sum()),int(((diff==1)|(diff==3)).sum()),int((diff==2).sum()))
                self.assertEqual(counts,(16,3,1) if name in ("local","both") else (5,10,5))
                self.assertEqual(len(set(row.tolist())),N)

    def test_controlled_images(self):
        a=practice(1,1)
        self.assertEqual(a["marks"].shape[0],BATCH)
        self.assertTrue(np.array_equal(a["marks"][::2,:8],a["marks"][1::2,:8]))
        self.assertTrue(np.array_equal(a["marks"][::2,11:],a["marks"][1::2,11:]))
        self.assertTrue(np.all((a["answer"][::2]!=a["answer"][1::2])==a["focus"][::2]))
        self.assertTrue(np.all((a["side"][::2]!=a["side"][1::2])==a["focus"][::2]))
        b=copy.deepcopy(a)
        b["answer"][:]=0
        b["side"][:]=1-b["side"]
        left=Scene(a)
        right=Scene(b)
        net=build("both",1)
        v=u=net.initial(left.n)
        w=net.matrix()
        with torch.no_grad():
            for t in range(left.length):
                l,v0,v=net(left.frame(),v,w)
                r,u0,u=net(right.frame(),u,w)
                self.assertTrue(torch.equal(l,r) and torch.equal(u,v))
                left.apply(l.numpy())
                right.apply(r.numpy())

    def test_meter(self):
        a=practice(2,1250)
        frame=Scene(a).frame()
        self.assertEqual(vision(frame).shape,(BATCH,81))
        frame[:,0,0,0]=0
        seen=vision(frame)
        frame[:,:,:,0]=0
        self.assertFalse(np.array_equal(vision(frame),seen))

    def test_scorer_and_restart(self):
        for mode in ("balanced","both","gru"):
            m=build(mode,2)
            a=practice(1,13)
            t,c=rollout(m,a)
            self.assertEqual(c["replay"],1)
            self.assertEqual(totals(grade(a,t))["pairs"],BATCH//2)
            t["pressure"].fill(False)
            t["errors"].fill(0)
            t["edges"].fill(False)
            t["edges"][-2]=True
            self.assertEqual(totals(grade(a,t))["complete_both"],BATCH//2)
            t["pressure"][0,::2]=True
            self.assertEqual(totals(grade(a,t))["complete_both"],0)

    def test_gradients(self):
        for mode in ARMS:
            net=build(mode,1)
            opt=torch.optim.AdamW(net.parameters(),lr=.0001)
            row=update(net,opt,1,1)
            self.assertGreater(row["gradient"],0)
            self.assertTrue(all(q.grad is not None and q.grad.abs().max()>0 for q in net.parameters()))


if __name__=="__main__":
    unittest.main()
