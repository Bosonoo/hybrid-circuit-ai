"""Control and physics checks for a paused, hypothetical paint change."""
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest

import numpy as np
import torch
import contract as io
from content import END
from duet import D
import mini_windows as ui
import paper_window as paper
from pause_grade import ribbon
import pause_school as school
import pause_ui as app
import pause_world as world
from pending import Pending,release
from recital import TRACE,RANK,confidence
from test_two import command


def fixture():
    layouts=world.stories(school.CHECK)
    board=world.desktop(layouts,school.CHECK,"cpu")
    board=app.Board(*(x[:1] for x in board))
    color=board.paint[0].float()/255.
    start=app.start(SimpleNamespace(body=io.rest(board.ribbon[:,0]),live=None))
    one=start._replace(window=start.window+ui.SHEET,chosen=~start.chosen.bool(),
                   colour=color[1:2],second=color[2:3])
    return one,board


class Desk(unittest.TestCase):
    def test_same_picture_has_four_branches(self):
        a=world.stories(school.CHECK)
        self.assertEqual(a[0]["request"],"Draw a blue house with a yellow door.")
        self.assertEqual(a[0]["ask"],"What about a red door?")
        self.assertEqual(a[0]["clarify"],"Shall I use red instead?")
        x=world.desktop(a,school.CHECK,"cpu")
        z=world.quadruple(x)
        for f in z:
            for group in f.chunk(4):
                self.assertTrue(torch.equal(group,f[:8]))
        screens,lines=world.resolutions(paper.Pad("cpu"),a,school.CHECK)
        self.assertEqual(len(lines),32)
        self.assertEqual(int(screens.focus.sum()),31)
        self.assertTrue(torch.equal(screens.frame[:8,:16],screens.frame[8:16,:16]))
        self.assertFalse(torch.equal(screens.frame[:8],screens.frame[8:16]))

    def test_held_dialogue_combinations(self):
        learned={(j,k) for _,i,j,k in school.prompts("train") if i==0}
        test={(j,k) for _,i,j,k in school.prompts("held") if i==0}
        self.assertFalse(learned&test)
        self.assertEqual(len(learned),30)
        self.assertEqual(len(test),10)
        for origins in world.SPLITS.values():
            for salt in origins:
                for q in world.stories(salt):
                    self.assertIn((q["alt"],q["parts"][1]),test)
                    self.assertNotIn(q["alt"],(q["a"],q["b"]))
                    self.assertEqual(len(set(q["mix"])),4)
                    self.assertEqual(q["parts"][0],q["parts"][1])

    def test_secondary_release_not_down(self):
        s,b=fixture()
        pressed,e,d=app.apply(b,s,None,command(s,2))
        self.assertTrue(torch.equal(s.second,pressed.second))
        self.assertFalse(bool(d))
        self.assertEqual(int(e),-1)
        stop,e,d=app.apply(b,pressed,None,command(pressed))
        self.assertEqual(int(e),int(b.identity[0,ui.WELLS,0]))
        self.assertTrue(torch.equal(stop.second,b.paint[:,0].float()/255.))
        self.assertTrue(torch.equal(stop.colour,s.colour))
        self.assertFalse(stop.canvas.any())
        self.assertEqual(int(stop.window),ui.SHEET)
        self.assertFalse(d.item())
        self.assertFalse(stop.body.buttons.any())

    def test_cross_or_left_does_not_change_secondary(self):
        s,b=fixture()
        for side,where in ((1,0),(2,1)):
            a,_,_=app.apply(b,s,None,command(s,side))
            a=a._replace(body=a.body._replace(cursor=b.ribbon[:,where]))
            end,e,_=app.apply(b,a,None,command(a))
            self.assertTrue(torch.equal(end.second,s.second))
            self.assertFalse(end.canvas.any())
            self.assertEqual(int(e),-1)

    def test_no_guard_for_bad_canvas_press(self):
        s,b=fixture()
        s=s._replace(body=io.rest(torch.tensor([[75.,87.]])))
        end,_,paint=app.apply(b,s,None,command(s,2))
        self.assertTrue(paint.item())
        self.assertEqual(int(end.canvas.sum()),1)
        self.assertTrue(torch.equal(end.raster[:,:,87,75],b.paint[:,2]))

    def test_tape_cannot_call_movement_a_valid_tap(self):
        target=np.asarray([35.,8.])
        coords=np.tile(target,(8,1))
        board=SimpleNamespace(ribbon=target.reshape(1,1,2),identity=np.zeros((1,3,1)))
        raw=np.asarray([0,0,0,1,1,0,0,0],bool)
        result=SimpleNamespace(window=np.full(8,app.RIBBON),button=raw,side=2*raw,
               applied=raw&False,held=raw,after=coords,speed=np.zeros(8),effect=np.full(8,-1))
        result.effect[5]=0
        self.assertIsNone(ribbon(board,0,result,coords,0,True)["fault"])
        self.assertEqual(ribbon(board,0,result,coords,0,False)["fault"],"forbidden")
        result.speed[2]=.34
        self.assertEqual(ribbon(board,0,result,coords,0,True)["fault"],"early")
        result.speed[2]=.0
        result.effect[5]=-1
        self.assertEqual(ribbon(board,0,result,coords,0,True)["fault"],"release")

    def test_verification_after_real_release(self):
        net=Pending(1).eval()
        st=net.initial(1)
        s,b=fixture()
        st.arm.first[:,1:]=s.colour
        st.arm.second[:,1:]=s.second
        st.arm.permit.fill_(1.)
        st.arm.proof.fill_(1.)
        st.slow.flatten(1)[:,D+5]=.25
        st.slow.flatten(1)[:,END+5]=1.
        o=app.observe(b,s)
        blank=o._replace(pixels=o.pixels*0.)
        q,start,held,tune,_=release(blank,st)
        self.assertTrue(held.item() and not start.item() and not tune.item())
        st=st._replace(pause=q)
        st.pause.talk.offer[:,1:]=b.paint[:,0].float()/255.
        st.pause.talk.offer[:,:1]=1.
        q,start,held,tune,_=release(o,st)
        self.assertFalse(start.item() or tune.item())
        st=st._replace(pause=q)
        q,start,held,tune,_=release(o,st)
        self.assertFalse(start.item() or tune.item())
        st.pause.talk.consent.fill_(1.)
        q,start,held,tune,_=release(o,st)
        self.assertTrue(tune.item() and held.item() and not start.item())
        st=st._replace(pause=q)
        changed=app.observe(b,s._replace(second=b.paint[:,0].float()/255.))
        self.assertFalse(release(changed,st)[1].item())
        st.held[:,1]=1.
        q,start,held,tune,_=release(changed,st)
        self.assertTrue(q.receipt.item() and not start.item())
        st=st._replace(pause=q)
        st.held[:,1]=0.
        self.assertFalse(release(changed._replace(fresh=~o.fresh),st)[1].item())
        self.assertFalse(release(o,st)[1].item())
        self.assertTrue(release(changed,st)[1].item())

    def test_ambiguous_direction_withheld(self):
        x=torch.eye(TRACE)[:1]
        b=torch.zeros(4,RANK,TRACE)
        self.assertFalse(confidence(x,b)[0].any())
        b[0,0,0]=1.
        self.assertTrue(confidence(x,b)[0][0,0])
        b[1,0,0]=1.
        self.assertFalse(confidence(x,b)[0].any())


if __name__=="__main__":
    unittest.main()
