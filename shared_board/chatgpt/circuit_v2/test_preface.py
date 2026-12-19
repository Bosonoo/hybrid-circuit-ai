import unittest
import torch
import preface as p
import fit_preface as learn


class Opening(unittest.TestCase):
    def test_occupied(self):
        layer=p.Initiation()
        with torch.no_grad():
            layer.start.weight.zero_()
            layer.start.bias.fill_(1.)
            layer.next[2,3]=1.
        prior=torch.zeros(5,p.t.ROWS)
        prior[:,2]=torch.tensor([1.,1.,1.,.5,.7])
        trace=torch.zeros(5,p.WINDOW)
        store=torch.zeros(5,p.t.ROWS,p.t.SITES,p.t.VOCAB)
        store[:,0,0,2]=1.
        store[1:,2,0,5]=1.
        active=torch.tensor([True,True,False,True,True])
        y,level=layer(prior,trace,store,active)
        self.assertTrue(y[:,3].eq(1.).all())
        torch.testing.assert_close(level[:,0],torch.tensor([0.,1.,0.,0.,.5]))
        layer.grounded=False
        self.assertEqual(float(layer(prior,trace,store,active)[1][0].detach()),1.)

    def test_ridge(self):
        reg=learn.Linear(3,3)
        mat=torch.eye(3)
        reg.add(mat,mat)
        layer=torch.nn.Linear(3,3)
        with torch.no_grad():
            info=reg.assign(layer)
        self.assertEqual(info["observations"],3)
        torch.testing.assert_close(layer(mat),mat,atol=1.e-5,rtol=0.)
