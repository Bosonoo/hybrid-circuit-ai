"""Real requested pixels, signed scan positions and the grammar holdout."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
from fourth_line import advance
from open_practice import held,EXACT
from open_world import histories,render,display,data
from paper_window import Pad
from word_world import sheet


class LongInstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.pad=Pad("cpu")

    def test_signed_contacts_continue_same_pitch_then_discharge(self):
        step=torch.zeros(1,48)
        step[0,0]=1.
        wrap=torch.zeros_like(step)
        wrap[0,16]=-1.
        wrap[0,32]=2.
        index=torch.arange(48)
        pos=torch.stack([4+8*(index%16),24+16*(index//16)],1).float()
        for j in range(64):
            self.assertEqual((step @ pos).tolist(),[[4+8*(j%16),24+16*(j//16)]])
            blank=advance(step,step,torch.zeros((1,1),dtype=torch.bool),wrap)
            self.assertTrue(torch.equal(step,blank))
            step=advance(step,F.pad(step[:,:-1],(1,0)),torch.ones((1,1),dtype=torch.bool),wrap)
        self.assertFalse(bool(step.any()))

    def test_question_only_differs_on_last_row(self):
        self.assertEqual(len(EXACT),52)
        option=EXACT[:-1]+"?"
        a=render(self.pad,[EXACT]*8,3312431)
        b=render(self.pad,[option]*8,3312431)
        self.assertTrue(torch.equal(a.frame[:,:64],b.frame[:,:64]))
        self.assertFalse(torch.equal(a.frame[:,64:80],b.frame[:,64:80]))
        self.assertTrue(torch.equal(a.frame[:,80:],b.frame[:,80:]))

    def test_old_screen_pixels(self):
        lines=["Paint a blue house with a yellow door.","Do not draw."]*4
        a=render(self.pad,lines,3312431)
        b=sheet(self.pad,lines,3312431)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b,strict=True)))
        with self.assertRaises(ValueError):
            render(self.pad,["a"*64]*8,3312431)

    def test_held_content_not_in_calibration(self):
        for i in (1,2,3):
            prior=data.practice(i)
            self.assertFalse(any(x==y or s==EXACT for s,x,y,_,_ in prior))
            self.assertEqual(sum("," in s and s.startswith("Paint ") for s,*_ in prior),36)
        self.assertEqual(sum(EXACT in rows for _,rows,_ in held()),1)

    def test_held_instruction_panels(self):
        for o in (data.CHECK,*data.DEV):
            n=8 if o==data.CHECK else 32
            h=histories(o,n)
            self.assertEqual(display(self.pad,h,o).frame.shape,(n*4,128,128))
            self.assertEqual(len(h["requests"]),4*n)
            self.assertTrue(all(47<len(x)<=63 for x in h["requests"]))
            self.assertEqual(h["requests"][0][:-1]+"?",h["requests"][2*n])
            if o==data.CHECK:
                self.assertEqual(h["requests"][0],EXACT)


if __name__=="__main__":
    unittest.main()
