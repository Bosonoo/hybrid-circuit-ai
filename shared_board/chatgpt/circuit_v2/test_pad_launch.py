"""Visible evidence, same-pixel independence and physical keyboard contracts."""
from hashlib import sha256
import itertools
import unittest
import torch
import contract as io
from book_pad import feedback
from book_pad_data import demo
from pad_launch import buttons,Launcher,lamps
from pad_sheet import PHYSICAL,optical,key_lines
from pad_trial import prompts
from pad_scores import KEYS,physical,move


class Tests(unittest.TestCase):
    def test_photometry(self):
        views=torch.arange(4).repeat(8)
        dev=Launcher("cpu",32)
        panel=dev.render(["Hi."]*32,"clean")[0]
        for mode in ("clean","exchange","erased"):
            image=panel+lamps(torch.zeros_like(panel),views,mode)*dev.light[:,None,None]
            expected=feedback(1+views if mode=="clean" else 4-views if mode=="exchange" else 0*views)
            torch.testing.assert_close(optical(image),expected,rtol=0,atol=1.e-6)
            changed=image.clone()
            changed[:,16:112]=.5
            self.assertTrue(torch.equal(optical(image),optical(changed)))

    def test_device(self):
        self.assertEqual(KEYS,PHYSICAL)
        self.assertEqual(tuple(io.KEYS[i] for i in PHYSICAL),("Tab","Enter","Esc"))
        for z,dest,miss in itertools.product(range(4),range(2),[True,False]):
            dropped=False
            for k,expect in demo(z,dest,miss)[1:]:
                key=KEYS[k-4]
                y,d=buttons(torch.tensor([z]),torch.tensor([key]),torch.tensor([miss and not dropped]))
                self.assertEqual(y.item(),expect)
                self.assertEqual(move(z,key,d.item()),expect)
                dropped|=d.item()
                z=expect
            self.assertEqual(z,dest+2)

    def test_electrodes(self):
        v=torch.zeros(4,io.K+1)
        v[:,1]=1.
        mod=torch.zeros(4,4)
        ids=torch.arange(4,8)
        on=torch.ones(4).bool()
        lines,_=key_lines(v,mod,ids,on.float(),on,~on)
        self.assertEqual((lines.argmax(1)-1).tolist(),list(KEYS)+[0])
        lifted,_=key_lines(v,mod,ids,on.float(),on,on)
        self.assertEqual(lifted.argmax(1).tolist(),[0,0,0,1])
        off,_=key_lines(v,mod,ids,on.float(),~on,~on)
        self.assertTrue(torch.equal(lifted,off))

    def test_panel_counts(self):
        total=0
        for j in range(8):
            q,views=prompts(32,j)
            self.assertEqual(views.tolist(),list(range(4))*(len(q)//4))
            self.assertTrue(all(q[i]==q[i-i%4] for i in range(len(q))))
            self.assertTrue(all(q[i]!=q[i+4] for i in range(0,32,8)))
            total+=len(q)
        self.assertEqual(total,272)

    def test_wrong_field_first(self):
        sample=dict(start=2,ticks=12,levels="0"*64,stuck=False,attempts=[[3,0,2,65]],
            events=[[3,0,2,2,65,False]],text=["a",""],screen=2,dropped=False,other=0,forbidden=0,
            invalid=0,read=True,end=True,held=False,fault=False)
        self.assertTrue(physical(sample,2,0,"a","clean")["exact"])
        miss=physical(sample,2,1,"a","clean")
        self.assertTrue(miss["wrong"])
        self.assertFalse(miss["exact"])
        sample["text"][0]="b"
        with self.assertRaises(AssertionError):
            physical(sample,2,1,"b","clean")
