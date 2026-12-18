"""Retain real ink, suppress only unreliable glyph current and verify feedback."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
from fit_quietink import fit
from quiet_ink import contrast,inhibit,strength
from ink_probe import sample,currents
import paper_window
import room_world
from proofread import Studio,echo


class Aperture(unittest.TestCase):
    def test_low_amplitude(self):
        coeff,checks=fit(1)
        self.assertTrue(all(x["passed"] for x in checks))
        self.assertGreater(float(coeff[1]),0.)
        paper=torch.full((4,128),.85)
        paper[:,45:54]-=torch.tensor([[0.],[.00001],[.065],[.65]])
        x=strength(paper,torch.ones_like(paper),torch.tensor([.7,.065,.065,.65]))
        self.assertTrue(torch.isclose(x[2],x[3]))
        gated=inhibit(paper,x,torch.tensor([False,True,True,True]),coeff)
        self.assertTrue(torch.equal(gated[0],paper[0]))
        self.assertTrue(torch.equal(gated[2:],paper[2:]))
        self.assertFalse(gated[1].any())

    def test_grid(self):
        pad=paper_window.Pad("cpu")
        a,ia=sample(pad,18231511,1,False,True)
        b,ib=sample(pad,18231511,1,True,False)
        self.assertTrue(torch.equal(ia,ib))
        self.assertEqual(len(ia.unique()),66)
        self.assertGreater(float(contrast(a).min()),.45)
        self.assertLess(float(contrast(b).max()),.07)
        x,u=currents(a)
        y,v=currents(b)
        torch.testing.assert_close(x,y,atol=3e-6,rtol=.00001)
        torch.testing.assert_close(u,v,atol=2e-6,rtol=.00001)
        self.assertEqual(int((u<.001).sum()),248)

    def test_fullscreen_cards_preserve_voltage_and_edges(self):
        class Source:
            def initial(self,n):
                return torch.zeros(n,1)
        pad=paper_window.Pad("cpu")
        task=echo.make(pad,18371731,2,"learn",n=4)
        glass,_=room_world.texture(4,18371731,"cpu")
        around=Studio(Source(),pad,task,glass)
        old=echo.Bench(Source(),pad,task)
        around.state.body.cursor.add_(glass.place)
        for clock in (0,1,2,5,6):
            for net in (around,old):
                net.state.clock.fill_(clock)
                net.state.pending.fill_(clock==2)
                net.state.written.fill_(clock>=2)
                net.state.letter.fill_(33)
            x,active,done=around.observe()
            expected,want,finished=old.observe()
            self.assertTrue(torch.equal(room_world.crop(x.pixels,glass),expected.pixels))
            self.assertTrue(torch.equal(x.cursor,expected.cursor+glass.place))
            self.assertTrue(torch.equal(active,want) and torch.equal(done,finished))


if __name__=="__main__":
    unittest.main()
