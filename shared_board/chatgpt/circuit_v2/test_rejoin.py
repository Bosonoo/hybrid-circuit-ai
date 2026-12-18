"""Contact state, off-path isolation, inhibition and detour controls."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest

import torch
import checkpoint as ck
from content import END
import contract as io
from duet import D
from fit_rejoin import audit,distances,estimate
from mature import RecentSpeed
from rejoin import Erased,Rejoin,Stitch,integrate
from steady import gain


def observe(st):
    n=len(st.held)
    return io.Observation(torch.zeros(n,3,128,128),torch.full((n,2),72.),
          torch.zeros(n,2),torch.zeros(n,3),torch.zeros(n,io.K+4),
          torch.full((n,),.02),torch.zeros(n),torch.ones(n,dtype=torch.bool))


class Contact(unittest.TestCase):
    def test_measured_detour_and_real_close(self):
        yes=torch.ones(2,1,dtype=torch.bool)
        no=~yes
        on=torch.tensor([[True],[False]])
        y=integrate(torch.zeros(2,4),torch.full((2,2),4.),on,no)
        self.assertEqual(y.tolist(),[[1.,0.,0.,128.],[0.,0.,0.,0.]])
        ribbon=integrate(y,torch.tensor([[3.,-4.],[3.,-4.]]),no,no)
        self.assertEqual(ribbon.tolist(),[[1.,-3.,4.,5.],[0.,0.,0.,0.]])
        x=integrate(ribbon,torch.tensor([[-3.,4.],[0.,0.]]),no,no)
        self.assertEqual(x.tolist(),[[1.,0.,0.,0.],[0.,0.,0.,0.]])
        closed=integrate(x,torch.zeros(2,2),no,yes)
        self.assertFalse(closed.bool().any())

    def test_two_readings_and_no_coefficient_leak(self):
        for seed in (1,2,3):
            p,v,y=distances(seed,False)
            c=estimate(v,y)
            h=audit(seed,c,True)
            self.assertNotEqual(h["origin"],p)
            self.assertEqual(h["right"],4096)
            readings=torch.tensor([.5,1.5,0.])
            contact=gain(readings,readings.flip(0),c)
            self.assertEqual((contact>.65).tolist(),[True,False,True])
            self.assertLess(float(gain(readings[1],readings[0],c)),.01)
            self.assertLess(float(gain(readings[0],readings[1],c)),.01)

    @torch.no_grad()
    def test_phase_freezes_only_on_authorised_free_return(self):
        net=Rejoin(1).eval()
        net.return_gain.copy_(torch.tensor([1.,-1.]))
        net.near_coeff.copy_(torch.tensor([49.,-37.]))
        st=net.initial(4)
        self.assertIsInstance(st,Stitch)
        st.pause.resumed[[0,1,2]]=1.
        st.stitch[:]=torch.tensor([[1.,-8.,7.,10.],[0.,0.,0.,0.],[1.,-8.,7.,10.],[1.,-8.,7.,10.]])
        st.slow.flatten(1)[:,D+5]=.12
        st.arm.routing[:]=1.
        obs=observe(st)
        obs.buttons[2,0]=1.
        active=torch.ones(4,1)
        parent=RecentSpeed.current(net,obs,st,active)
        out=net.current(obs,st,active)
        self.assertEqual(ck.differences(tuple(x[1:] for x in parent),tuple(x[1:] for x in out)),0.)
        self.assertEqual(float(out[1][0]),0.)
        self.assertAlmostEqual(float(out[3][0]),.12)
        self.assertEqual(float(out[0][0,79,64]),1.)
        self.assertFalse(net.current(obs,st,active*0.)[0].any())
        self.assertFalse(net.current(obs,st,active*0.)[1].any())
        active[0]=0.
        self.assertEqual(ck.differences(RecentSpeed.current(net,obs,st,active),net.current(obs,st,active)),0.)

    @torch.no_grad()
    def test_live_measurement_is_required(self):
        for cls in (Rejoin,Erased):
            n=cls(1).eval()
            st=n.initial(2)
            st.arm.permit[:]=1.
            st.arm.proof[:]=1.
            st.slow.flatten(1)[:,END+5]=1.
            st.slow.flatten(1)[:,D+5]=.18
            obs=observe(st)._replace(keys=st.held[:,3:])
            obs.buttons[0,0]=1.
            o,new,_=n.tick(obs,st)
            self.assertIsInstance(new,Stitch)
            self.assertTrue((new.pause.pending==1.).all())
            self.assertEqual(new.stitch[:,0].tolist(),[float(cls is Rejoin),0.])
            self.assertFalse((o.pressure[:,:2]>.65).any())


if __name__=="__main__":
    unittest.main()
