"""Authority test plumbing. No measured trial is shortened or altered."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
from types import SimpleNamespace

import torch
import checkpoint as ck
import contract as io
from mature import RecentSpeed
import paper_window as w
import pause_school as lesson
import pause_world as world
import pause_ui as app
import return_cases as cases
from return_guard import Audit
from sustain import contact,Brush,Patient
from test_pending import fixture


class Return(unittest.TestCase):
    def test_pressure_trace(self):
        v=torch.zeros(1,2,2)
        held=torch.zeros(1,3)
        enabled=torch.ones(1,1,dtype=torch.bool)
        lanes=torch.ones(1,5)
        for j in range(3):
            y,v=contact(lanes,held,enabled,v,lanes[:,:1])
            self.assertEqual(bool(y[0,0]),j==2)
        self.assertTrue(torch.equal(y,lanes))
        held[:,0]=1
        y,v=contact(lanes,held,enabled,v,lanes[:,:1]*0.)
        self.assertEqual(float(y[0,0]),1.)
        self.assertEqual(float(y[0,1]),0.)
        y,v=contact(lanes,held,~enabled,v,lanes[:,:1]*0.)
        self.assertTrue(torch.equal(y,lanes))
        self.assertFalse(bool(v.any()))

    @torch.no_grad()
    def test_apply_honours_a_bad_press(self):
        s,b=fixture()
        for cls in (Brush,Patient):
            net=cls(1).eval()
            st=net.initial(1)
            o=app.observe(b,s)
            for cut in (True,False):
                y,st,p=net.tick(o,st,cut=cut)
                self.assertEqual(st.preceding.shape,(1,2,2))
                self.assertTrue(all(torch.isfinite(x).all() for x in y))
        s=s._replace(live=st)
        baseline=net.tick(o,st)
        a=Audit(net,1,"cpu")
        self.assertEqual(ck.differences(baseline,a.tick(o,st)),0.)

    @torch.no_grad()
    def test_owner_surface_and_clock(self):
        pad=cases.Owner("cpu")
        n=8
        net=RecentSpeed(1).eval()
        for block in range(8):
            screen,lines=cases.owner(pad,lesson.CHECK,block,n)
            self.assertEqual(len(lines),4*n)
            self.assertLessEqual(max(map(len,lines)),47)
        for block in (2,3):
            screen,lines=cases.owner(pad,lesson.CHECK,block,n)
            state=w.initial(net,screen)
            now=state._replace(t=screen.reveal)
            o,p,valid=pad.observe(screen,now)
            self.assertTrue(valid[:2*n].all())
            self.assertFalse(valid[2*n:3*n].any())
            self.assertTrue(valid[3*n:].all())
            later=now._replace(t=screen.reveal+3,previous=p)
            other,p,allowed=pad.observe(screen,later)
            self.assertFalse(allowed[2*n:].any())
            self.assertTrue(allowed[:2*n].all())
            if block==3:
                self.assertFalse(other.fresh[2*n:].any())
                self.assertTrue((other.age[2*n:]>=.08).all())
            else:
                self.assertTrue(other.fresh.all())
                self.assertFalse(torch.equal(p[:2*n,:8,:8],p[2*n:,:8,:8]))

    @torch.no_grad()
    def test_paired_receipts_only_change_visible_surface(self):
        layouts=world.stories(lesson.CHECK)
        n=len(layouts)
        b=world.desktop(layouts,lesson.CHECK,"cpu")
        net=RecentSpeed(1).eval()
        body=io.rest(torch.ones(n,2)*66.)
        s=app.start(SimpleNamespace(body=body,live=net.initial(n)))
        s=s._replace(window=s.window+3,chosen=~s.chosen.bool(),colour=b.paint[:,0].float()/255.,
                     second=b.paint[:,1].float()/255.)
        before=app.observe(b,s)
        for k in (0,1):
            board,sim=cases.alternative({"sim":s,"world":b},layouts,k)
            same=app.observe(board,sim)
            self.assertTrue(torch.equal(before.pixels,same.pixels[:n]))
            self.assertTrue(torch.equal(before.pixels,same.pixels[n:2*n]))
            for j in (2,3):
                self.assertTrue((before.pixels!=same.pixels[j*n:(j+1)*n]).flatten(1).any(1).all())
            self.assertTrue(torch.equal(before.pixels,app.observe(b,s).pixels))


if __name__=="__main__":
    unittest.main()
