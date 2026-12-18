"""An eye swap changes only rendered light on the selected side of the screen."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import readback as r


class Empty:
    def initial(self,n):
        return (torch.zeros(n,2),)


class Effects(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old,cls.new=r.pads("cpu",2)
        cls.text=r.conversation(8)[0][0]

    def render(self,arm):
        view,_=r.shown(self.old,self.new,2,self.text,17922179,arm)
        before=r.ui.begin(Empty(),view)
        note=before.echo.clone()
        note[:,0]=ord("R")-32
        now=before._replace(echo=note,t=view.reveal,position=before.position+1)
        return r.ui.observe(self.old,view,now)[0].pixels,view

    def test_independent_sides(self):
        original,v=self.render("familiar")
        print_only,u=self.render("reply")
        note_only,w=self.render("question")
        all_new,s=self.render("clean")
        self.assertTrue(torch.equal(v.frame,u.frame) and torch.equal(w.frame,s.frame))
        self.assertTrue(torch.equal(original[:,:,:72],print_only[:,:,:72]))
        self.assertTrue(torch.equal(original[:,:,72:],note_only[:,:,72:]))
        self.assertTrue(torch.equal(all_new[:,:,:72],note_only[:,:,:72]))
        self.assertTrue(torch.equal(all_new[:,:,72:],print_only[:,:,72:]))
        self.assertFalse(torch.equal(original,print_only))
        self.assertFalse(torch.equal(original,note_only))

    def test_controls_keep_the_test_display(self):
        a,s=self.render("clean")
        for arm in r.CONTROL:
            b,t=self.render(arm)
            self.assertTrue(torch.equal(a,b))
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(s,t,strict=True)))

    def test_hidden_fault_does_not_change_the_presented_question(self):
        _,s=self.render("clean")
        for arm in ("wrong","missing","late_wrong"):
            _,t=self.render(arm)
            self.assertTrue(torch.equal(s.frame,t.frame))
            self.assertTrue(torch.equal(s.when,t.when))
            self.assertFalse(torch.equal(s.kind,t.kind))

    def test_teacher_retains_the_original_keyboard(self):
        self.assertTrue(torch.equal(self.old.atlas,self.new.atlas))
        self.assertTrue(torch.equal(self.old.layout,self.new.layout))
        self.assertTrue(torch.equal(self.new.glyphs[0],self.old.glyphs[2]))
        self.assertFalse(torch.equal(self.new.glyphs[0],self.old.glyphs[0]))


if __name__=="__main__":
    unittest.main()
