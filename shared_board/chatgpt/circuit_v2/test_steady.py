"""Mechanical boundaries and separation of primary and secondary contact."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch

from desk import currents
from fit_steady import estimate,series
from independent import Independent
from paint_proof import verify
from pending import Pending
import pause_ui as app
from steady import Steady,gain,regulate
from test_pending import fixture


class Pressure(unittest.TestCase):
    def test_recent_correction_or_current_correction(self):
        coeff=estimate(*series(1,False))
        a=torch.tensor([[.18],[.18],[1.],[.18]])
        b=torch.tensor([[.18],[1.],[.18],[.68]])
        current=gain(a,b,coeff)
        self.assertEqual((current>.65).flatten().tolist(),[True,False,False,False])
        y=torch.ones(4,4)
        buttons=torch.zeros(4,3)
        buttons[1,0]=1.
        buttons[2,1]=1.
        out=regulate(buttons,y,current,torch.tensor([[1],[1],[1],[0]],dtype=torch.bool))
        self.assertLess(out[1,1],.35)
        self.assertLess(out[2,0],.35)
        self.assertEqual(out[1,0],1.)
        self.assertEqual(out[2,1],1.)
        self.assertTrue(torch.equal(out[:,2:],y[:,2:]))
        self.assertTrue(torch.equal(out[3],y[3]))

    @torch.no_grad()
    def test_search_does_not_open_the_primary_receipt(self):
        net=Independent(1).eval()
        live=net.initial(1)
        sim,board=fixture()
        obs=app.observe(board,sim)
        for seek in (False,True):
            live.pause.seek.fill_(float(seek))
            raw,a=Pending.attend(net,obs,live)
            revised,b=net.attend(obs,live)
            self.assertTrue(torch.equal(raw.energy,revised.energy))
            for j,(x,y) in enumerate(zip(currents(a),currents(b),strict=True)):
                if seek and j==6:
                    self.assertTrue(x.item() and not y.item())
                else:
                    self.assertTrue(torch.equal(x,y))
        previous=torch.tensor([[1.,0.,1.,1.,1.]])
        yes=torch.ones(1,1,dtype=torch.bool)
        for v,expected in ((a,False),(b,True)):
            stamp=currents(v)[6]>.5
            self.assertEqual(verify(previous,stamp,~yes,yes)[1].item(),expected)
            self.assertFalse(verify(previous,stamp,~yes,~yes)[1].item())
            self.assertFalse(verify(previous*0.+torch.tensor([[1.,0.,0.,0.,0.]]),stamp,~yes,yes)[1].item())

    @torch.no_grad()
    def test_velocity_is_part_of_the_returned_state(self):
        net=Steady(1).eval()
        st=net.initial(1)
        sim,board=fixture()
        obs=app.observe(board,sim)._replace(displacement=torch.tensor([[.3,.4]]))
        _,next_state,_=net.tick(obs,st)
        self.assertAlmostEqual(next_state.velocity.item(),.5)
        self.assertEqual(st.velocity.item(),0.)
        self.assertEqual(type(st),type(next_state))


if __name__=="__main__":
    unittest.main()
