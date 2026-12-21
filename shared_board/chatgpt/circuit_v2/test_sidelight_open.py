"""Independent masking, spacing, and simulated-time checks for SIDELIGHT."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sidelight_open import Spaced,Pins,shadow,request,let_in
from inset_cell import ascii_light
from sidelight_grade import whole
from sidelight_run import view,grade,base


class Port:
    def encode(self,raw):
        return [int(v)+8 for v in raw]

    def decode(self,pieces):
        return "".join(chr(j+24) for j in pieces)


class Test(unittest.TestCase):
    def test_space_all(self):
        w=torch.ones(4096,64)
        plain=Pins(w,Port())
        new=Spaced(w,Port())
        line=ascii_light("Cia sat by Dee.")
        a,b=plain.encode(line),new.encode(line)
        self.assertTrue(torch.equal(a.x,b.x))
        for q in range(4):
            self.assertEqual(int(b.pieces[q,0]),8)
            self.assertTrue(torch.equal(a.pieces[q,:-1],b.pieces[q,1:]))
        self.assertTrue(torch.equal(a.pieces[4:],b.pieces[4:]))
        self.assertTrue(torch.equal(plain.encode(line).pieces,a.pieces))

    def test_causal(self):
        x=dict(opening=dict(text="Cat."),story=dict(ids=[10,11,12]))
        s=shadow(x,2,Port())
        x["story"]["ids"][2]=90
        self.assertEqual(s,shadow(x,2,Port()))
        self.assertNotEqual(s,shadow(x,3,Port()))

    def test_receipt(self):
        y=torch.zeros(3,4096)
        mask=torch.arange(4096).ge(8)
        w=dict(w=[0.]*14+[5.],threshold=.5)
        _,v,on=request(y,torch.tensor([[0.],[0.],[1.]]),torch.tensor([True,False,True]),w,mask,
                       torch.zeros(4096,7,dtype=torch.float64))
        self.assertEqual(on.tolist(),[True,False,False])
        self.assertEqual(v.tolist(),[v[0].item()]*3)
        w["threshold"]=1.
        self.assertFalse(request(y,torch.zeros(3,1),torch.ones(3,dtype=torch.bool),w,mask,
                         torch.zeros(4096,7,dtype=torch.float64))[2].any())

    def test_selection(self):
        z=torch.zeros(3,10)
        class Dummy:
            def admit(self,x,act,fetch):
                self.calls=[fetch(j) for j in range(len(act)) if act[j]]
                return z+2,((z+3,),(z+4,))
        who=Dummy()
        y,s=let_in(who,z,((z+8,),(z+9,)),None,torch.tensor([False,True,False]),lambda j:j)
        self.assertEqual(who.calls,[1])
        self.assertEqual(y[:,0].tolist(),[0,2,0])
        self.assertEqual(s[-1][0][:,0].tolist(),[9,4,9])

    def test_word_boundary(self):
        self.assertTrue(whole(" Max after","Max",space=True))
        self.assertFalse(whole(" Maxine","Max",space=True))
        self.assertFalse(whole("Max","Max",True,True))
        self.assertTrue(whole(" Max","Max",True,True))
        self.assertFalse(whole(" Max","Max",False,True))
        self.assertEqual(view.GAIN,10.)
        self.assertEqual(grade.NEXT,base.NEXT)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
