import unittest
import torch
from book_rivet import Rivet
from book_residual import Residual
from galley_run import replay,state_distance
from weft_cell import (Binder,Weft,WORDS,STATE,WIDTH,N,P,C,H,aim,alphabet_taps,
                       integrate,patches,TYPES)
from weft_train import light,write_sequence,objective


class Sheet:
    def decode(self,ids):
        return ("Ke","ir"," says"," hi","?"," table"," blue","!"," an"," A"," story")[ids[0]%11]


def display():
    # Four turns with unequal lengths. This index can be recovered from
    # boundary symbols alone. No scoring signal is present.
    rows=[[8,9,10,11,12],[13,14,15],[16,17,11],[18,12]]
    x=[0]
    pos=torch.zeros(4,N+1,dtype=torch.long)
    for i,part in enumerate(rows):
        x.append(1)
        pos[i,N-len(part):N]=torch.arange(len(x),len(x)+len(part))
        x.extend(part)
        pos[i,N]=len(x)
        x.append(3)
    p=torch.tensor(x)[None].expand(2,-1).clone()
    p[1,2:4]=torch.tensor([10,13])
    return p,pos[None].expand(2,-1,-1)


class Acts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(14739)
        self.sheet=Sheet()

    def test_extraction(self):
        shapes,codes=alphabet_taps(self.sheet)
        ids=torch.tensor([[8,9,10,11,12]+[0]*(N-5)])
        frame=torch.cat((torch.zeros(1,N,H*2),shapes[ids],codes[ids]),-1)
        valid,length,values=patches(frame,codes[3])
        self.assertEqual(valid.nonzero()[:,1].tolist(),[0,2,3])
        self.assertEqual(length[0,0].item(),2)
        self.assertTrue(torch.equal(values[0,0].reshape(P,C),codes[[8,9,3]+[0]*(P-3)]))
        self.assertTrue(torch.equal(values[0,2].reshape(P,C),codes[[10,3]+[0]*(P-2)]))

    def test_competition(self):
        z=torch.randn(7,WORDS,N)
        starts=torch.ones(7,N,dtype=torch.bool)
        starts[:,:-2]=False
        a,b=aim(z,starts,False)
        d,e=aim(z,starts,True)
        self.assertGreater((a-d).abs().max().item(),.01)
        self.assertTrue(torch.allclose(d.sum(-1,keepdim=True)+e,torch.ones_like(e)))
        self.assertFalse(d[:,:,:-2].any())
        old=torch.rand(7,WORDS,24)
        self.assertLessEqual(integrate(old,d,e,torch.rand(7,N,24)).max().item(),1.)
        w,keep=aim(z,torch.zeros_like(starts),True)
        self.assertTrue(torch.equal(integrate(old,w,keep,torch.rand(7,N,24)),old))

    @torch.no_grad()
    def test_same_history(self):
        tokens,pos=display()
        for body in (Rivet("small",False),Residual("small")):
            b=Binder("paired")
            act=Weft(body,b,self.sheet)
            y,s=act(tokens)
            baseline,_=body(tokens)
            self.assertTrue(torch.equal(y,baseline))
            prod=light(body,alphabet_taps(self.sheet),tokens,pos)
            w,bank,read=write_sequence(b,prod,2)
            torch.testing.assert_close(s[-1][1],bank.flatten(1),rtol=1.e-5,atol=2.e-6)
            torch.testing.assert_close(s[-1][2],read)
            self.assertEqual(s[-1][1].shape[-1],STATE)
            self.assertEqual(s[-1][0].shape[-1],N*WIDTH)
            before=replay(s)
            b.read.bias[0]=8.
            z,r=act(tokens)
            self.assertTrue((r[-1][2][:,0]>.9).all())
            t=torch.tensor([[2,8,9,3],[2,10,12,3]])
            out,new=act(t,r)
            self.assertTrue(torch.equal(new[-1][1],r[-1][1]))
            act.off=True
            off,other=act(t,r)
            self.assertGreater((out-off).abs().max().item(),.001)
            self.assertTrue(torch.equal(out[:,-1],off[:,-1]))
            self.assertEqual(state_distance(new,other),0.)
            self.assertEqual(state_distance(s,before),0.)

    @torch.no_grad()
    def test_causality_and_restart(self):
        body=Rivet("small",False)
        net=Weft(body,Binder("paired"),self.sheet)
        net.binder.read.bias[3]=9.
        x,_=display()
        x=torch.cat((x,torch.tensor([[2,8,9,3],[2,17,11,3]])),1)
        y,state=net(x)
        v=net.initial(2)
        outs=[]
        for xj in x.T:
            step,v=net(xj[:,None],v)
            outs.append(step)
        torch.testing.assert_close(y,torch.cat(outs,1),atol=3.e-5,rtol=1.e-5)
        self.assertLess(state_distance(state,v),4.e-5)
        for t in [4,13,x.size(1)-3]:
            _,saved=net(x[:,:t])
            a,b=net(x[:,t:],saved)
            other=replay(saved)
            c,d=net(x[:,t:],other)
            self.assertTrue(torch.equal(a,c))
            self.assertEqual(state_distance(b,d),0.)
            z=x.clone()
            z[:,t:]=12
            h,_=net(z)
            self.assertTrue(torch.equal(y[:,:t],h[:,:t]))
        blank=torch.zeros(2,1,dtype=torch.long)
        _,fresh=net(blank,state)
        self.assertFalse(any(z.any() for z in fresh[-1]))

    def test_ignored_teacher(self):
        body=Rivet("small",False)
        x,pos=display()
        x=x.repeat(6,1)
        feat=light(body,alphabet_taps(self.sheet),x,pos.repeat(6,1,1))
        target=torch.zeros(12,P,dtype=torch.long)
        target[:8,:3]=torch.tensor([8,9,3])
        markers=torch.zeros(12,4,N)
        other=markers.clone()
        other[:,0,-5]=1.
        for name in TYPES:
            layer=Binder(name)
            def grad(info):
                loss,_=objective(layer,(feat,info,target,alphabet_taps(self.sheet)[1]))
                return torch.autograd.grad(loss,layer.write.weight)[0]
            same=torch.equal(grad(markers),grad(other))
            self.assertEqual(same,name in ("single","settle"))


if __name__=="__main__":
    unittest.main()
