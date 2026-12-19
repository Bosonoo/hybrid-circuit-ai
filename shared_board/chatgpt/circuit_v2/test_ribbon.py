"""RIBBON apparatus tests with a mock language source and motor, no checkpoint."""
import sys
from pathlib import Path
import unittest
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_keyway import synthetic
from galley_run import codes
from ribbon_port import initialize,choose,RETURN
from ribbon_cases import grade,limit,scene,questions
from ribbon_cell import Ribbon,observe,return_cap,predicted
from ribbon_world import Editor
from ribbon_screen import write


class Fixed:
    def __call__(self,x,state=None):
        k=0 if state is None else int(state[0][0])+1
        v=torch.full((1,1,4096),-1.e6)
        v[0,0,180 if k==0 else 3]=1.
        return v,((torch.tensor([[k]]),),)


class MockPort:
    def __init__(self,word):
        self.mask=torch.ones(4096,dtype=torch.bool)
        self.output={180:np.array([RETURN if c=="\n" else ord(c)-32 for c in word],np.int16)}

    def encode(self,row):
        return list(row+8)


class MockBody(Ribbon):
    def __init__(self,w,text):
        self.net=Fixed()
        self.seed=1
        self.p={"out.weight":np.zeros((3,4))}
        self.w=w
        self.port=MockPort(text)

    def drive(self,s,aim,pos,held):
        v=aim-pos
        d=np.linalg.norm(v)
        move=v*min(1.,5.99/(float(d)+1.e-8))
        return np.array([*move,float(d<=1. and not held)],np.float32),s._replace(held=held)


class TestRibbon(unittest.TestCase):
    def test_alphabet_mask_does_not_supply_an_end(self):
        mask=torch.zeros(4096,dtype=torch.bool)
        mask[[3,42]]=True
        scores=torch.full((4096,),-500.)
        scores[18]=300.
        scores[42]=0.
        rng=initialize(1)
        self.assertEqual(choose(scores,rng)[0],18)
        self.assertEqual(choose(scores,rng,mask)[0],42)
        self.assertTrue(torch.equal(choose(scores,rng,mask)[1],choose(scores,rng,mask)[1]))

    def test_blank_and_full_rows(self):
        bank,w=synthetic()
        page=Editor(bank,scene("long",0),"Type")
        x=page.frame()
        np.testing.assert_array_equal(return_cap(x),page.enter)
        self.assertEqual(observe(w,x)[0],0)
        self.assertEqual(observe(w,x)[1].size,0)
        page.fragment="K"*64
        page.row=7884
        page.changed=True
        n,v=observe(w,page.frame())
        self.assertEqual(n,7884)
        np.testing.assert_array_equal(v,codes(page.fragment))
        later,p=predicted(n,v,3)
        self.assertEqual((later,list(p)),(7885,[3]))
        self.assertEqual(predicted(9999,v,RETURN)[0],0)

    def test_rolled_delivery_with_same_letter_and_return(self):
        bank,w=synthetic()
        value="A!z"+"r"*66+"\n\n"+"Same..."+"f"*25
        bot=MockBody(w,value)
        page=Editor(bank,scene("short",0),"Try it")
        with torch.inference_mode():
            new,tape,info=write(bot,bot.birth(),page,16000,"local")
        self.assertTrue(info["clean"],info)
        self.assertEqual(info["dropped"],2)
        self.assertEqual(info["retries"],2)
        self.assertEqual(info["lines"],3)
        self.assertEqual(page.send,value)
        self.assertLessEqual(len(new.memory.expected),64)
        self.assertEqual(tape.shape[1],3)

    def test_early_and_late_require_both_references(self):
        first="Jessa saw a lantern. "+"test "*1300
        r=grade(0,"long",0,first,"end")
        self.assertEqual((r["early"],r["late"],r["answered"]),(1,0,0))
        r=grade(0,"long",0,first+"Jessa had the lantern.","end")
        self.assertEqual((r["early"],r["late"],r["answered"]),(1,1,0))
        self.assertEqual(grade(0,"long",1,"lamp","end")["answered"],0)
        self.assertEqual(grade(0,"long",1,"lantern","end")["answered"],1)

    def test_budget_halts_before_next_action(self):
        bank,w=synthetic()
        page=Editor(bank,scene("short",0),"Read")
        bot=MockBody(w,"Test")
        with torch.inference_mode():
            new,tape,info=write(bot,bot.birth(),page,3000,"trial",1)
        self.assertEqual(info["draws"],1)
        self.assertEqual(info["exhausted"],1)
        self.assertEqual(page.text,"Test")
        self.assertFalse(page.done or page.down or page.pending or info["clean"])

    def test_task_unknown_to_device(self):
        a=scene("long",0)
        b=scene("short",0)
        self.assertEqual({**a,"label":b["label"]},b)
        self.assertEqual(limit("long",0),limit("short",0))
        self.assertEqual(questions(1,"long")[1],questions(1,"short")[1])
        self.assertFalse(grade(0,"hold",0,"I'll do it","end")["answered"])
