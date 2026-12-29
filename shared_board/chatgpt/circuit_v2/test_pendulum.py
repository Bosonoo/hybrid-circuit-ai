"""PENDULUM operator and unmodified four-way readout checks."""
from pathlib import Path
import unittest,sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pendulum_cell as p
from pendulum_cell import torch,prior

class Rotor(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(301277)
        torch.set_num_threads(1)
        self.valid=torch.arange(52)[None,:]<torch.tensor([1,7,21,52])[:,None]
        self.x=torch.randn(4,52,prior.parent.WIDTH)
        self.x[:,:,p.FEATURE-1].sigmoid_()

    def test_real_parallel(self):
        for mode in p.TRAIN[1:]:
            m=p.Turning(mode).double()
            with torch.no_grad():
                m.gate.weight.normal_(std=.18)
                m.gate.bias.normal_(std=.2)
            x=self.x.double().requires_grad_()
            dt=torch.rand_like(x[:,:,0])*4.
            obs=(x,None,self.valid)
            def result(serial):
                y=m(obs,interval=dt,reference=serial)
                obj=sum(v.sin().sum()for v in y)
                return (*y,*torch.autograd.grad(obj,[x,*m.parameters()]))
            ref=result(True)
            elec=result(False)
            worst=max(float((u-v).abs().max().detach())for u,v in zip(ref,elec,strict=True))
            self.assertLess(worst,1.e-9)
            print("PENDULUM",mode,"max score or gradient residual",worst)
            self.assertFalse(ref[3][~self.valid].count_nonzero())
            z=m.local(x).tanh()*self.valid[:,:,None]
            h,last=p.sweep(mode,z,self.valid,m.gate,dt)
            for state in (h,last):
                self.assertLessEqual(float(state.reshape(-1,2).norm(dim=-1).max().detach()),math.sqrt(2.)+1.e-12)
            mask=self.valid[:,:,None]
            x2=torch.where(mask,x,1.e6)
            padded=m((x2,None,self.valid),interval=dt)
            for a,b in zip(padded,elec[:3],strict=True):self.assertTrue(torch.equal(a,b))

    def test_neutral(self):
        m=prior.Decide()
        obs=(self.x,None,self.valid)
        x=m(obs)
        first=[]
        for mode in p.TRAIN:
            net=p.extend(m,mode)
            self.assertEqual(sum(w.numel()for w in net.parameters()),p.SIZES[mode])
            y=net(obs)
            for old,new in zip(x,y,strict=True):
                torch.testing.assert_close(old,new,rtol=0,atol=3.e-5)
                self.assertTrue(torch.equal(old.argmax(1),new.argmax(1)))
            if mode=="plain":continue
            y[0][:,1].sum().backward()
            self.assertTrue(all(v.grad.isfinite().all()and v.grad.abs().sum()>0 for v in net.gate.parameters()))
            first.append(net.gate.weight.grad.clone())
        torch.testing.assert_close(first[0],first[1],rtol=0,atol=1.e-6)
        self.assertFalse(torch.equal(first[2],first[3]))

    def test_intervals(self):
        q=torch.randn(3,24,dtype=torch.double)
        b=torch.randn(24,dtype=torch.double)
        x=torch.rand(3,24,2,dtype=q.dtype)
        u=torch.rand_like(x)
        v=torch.rand(3,1,dtype=q.dtype)
        t=torch.rand_like(v)
        for mode in p.TRAIN[1:]:
            r,f=p.rates(mode,q,b,v+t)
            self.assertLessEqual(float(r.abs().max()),1.)
            _,before=p.rates(mode,q*0,b,v)
            r1,after=p.rates(mode,q,b,t)
            moved=p.rotate(u,before)
            y=r1[...,None]*p.rotate(moved,after)+(1.-r1.abs())[...,None]*x
            expected=r[...,None]*p.rotate(u,f)+(1.-r.abs())[...,None]*x
            torch.testing.assert_close(y,expected,rtol=0,atol=2.e-15)
            if mode in ("positive","signed"):self.assertFalse(f.count_nonzero())
            else:self.assertTrue(f.count_nonzero())
        a=p.rates("turn",q,b,v,True)
        for j,k in zip(a,p.rates("clock",q,b,v),strict=True):self.assertTrue(torch.equal(j,k))

    def test_erasures(self):
        x=torch.randn(2,13,4,2,dtype=torch.double)
        r=torch.zeros(2,13,4,dtype=torch.double,requires_grad=True)
        f=torch.ones_like(r)
        parallel=p.parallel(x,r,f)
        simple=p.serial(x,r,f)
        for a,b in zip(parallel,simple,strict=True):self.assertTrue(torch.equal(a,b))
        for item in (parallel,simple):
            self.assertTrue(torch.autograd.grad(sum(v.sum()for v in item),r)[0].isfinite().all())


if __name__=="__main__":unittest.main()
