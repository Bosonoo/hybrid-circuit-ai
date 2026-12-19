"""Sensor, controller and grader checks without a copy of the external simulator."""
import unittest
from hashlib import sha256

import numpy as np
import torch

from postmark_cases import TARGETS,SCHOOL,visits
from postmark_fresh import extra,pairs
from postmark_optic import response,contacts,blank
from postmark_cell import gate_time,zero,choose
from postmark_train import Band
from keypost_scores import check
from waitkey_scores import schedule


class Optical(unittest.TestCase):
    def test_no_training_pair(self):
        self.assertEqual(len(set(TARGETS+SCHOOL)),4128)
        tests={s[3] for s in extra()}
        self.assertEqual(len(tests),32)
        self.assertFalse(tests&set(TARGETS+SCHOOL))
        for _,j,a,b in pairs():
            self.assertEqual(a[j]+b[j],"dq")
            self.assertEqual(sum(x!=y for x,y in zip(a,b)),1)
        all_cases=list(visits())
        self.assertEqual(len(all_cases),256)
        self.assertEqual(len(list(schedule())),64)
        for n,k in schedule():
            self.assertTrue(k[6])
            self.assertEqual(k[1:],all_cases[n][1:])

    def test_export(self):
        torch.manual_seed(8)
        band=Band()
        params={k:v.detach().numpy() for k,v in band.named_parameters()}
        x=np.random.default_rng(44).normal(size=(3,24,64)).astype(np.float32)
        with torch.no_grad():
            a=band(torch.tensor(x)).numpy()
        np.testing.assert_allclose(a,response(params,x),atol=1e-5,rtol=1e-5)
        self.assertEqual(sum(v.size for v in params.values()),51979)

    def test_letter_collision(self):
        # Propagate a deliberate difference beyond x+8.
        params={}
        for n,k in enumerate([7,7,5,1],1):
            params["l"+str(n)+".weight"]=np.ones((1,1,k),np.float32)
            params["l"+str(n)+".bias"]=np.zeros(1,np.float32)
        x=np.zeros((2,1,64),np.float32)
        x[0,0,21]=1.
        z=response(params,x)
        self.assertEqual(z[0,0,12],z[1,0,12])
        self.assertGreater(z[0,0,18],z[1,0,18])

    def test_repetition(self):
        signals=np.full((2,27,64),-10.,np.float32)
        for i in range(2):
            signals[i,0,[9,15,21]]=5.
            signals[i,8,[9,15,21]]=5.
        signals[1,0,15]=-10.
        y,x=contacts(signals)
        np.testing.assert_array_equal(y.argmax(-1),[[7,7,7],[7,7,26]])
        ok,gate=choose(*y,x)
        self.assertEqual(gate,1.)
        np.testing.assert_array_equal(ok,[1,1,0])
        y[1,0,6]=2.
        self.assertFalse(choose(*y,x)[1])
        self.assertFalse(choose(blank(),blank(),x)[1])

    def test_recovery(self):
        p={"out.weight":np.ones((3,21),np.float32)}
        for timer,t in [(False,17),(True,4)]:
            state=zero(p)
            val=np.zeros(3,np.float32)
            for j in range(23):
                val,r,w,s=gate_time(state,j==0,val,timer)
                state=state._replace(watch=w,recovery=r)
                self.assertEqual(s,0<j<=t)
            self.assertEqual(int(val.sum()),int(timer))

    def test_tape(self):
        motion=np.zeros((8,3),np.float32)
        motion[::2,-1]=.8
        row=dict(arm="quick",ticks=8,trajectory=sha256(motion.tobytes()).hexdigest(),
                 down=0,first=1,edge_times=[2,4,6,8],edit_times=[2,4,6],active=1,released=4,
                 edits=3,full=1,misses=0,waiting=0,exact=1,committed=1,wrong_edit=0,
                 early=0,drop=0,delay=0)
        check(motion,row)
        with self.assertRaises(AssertionError):
            check(motion,dict(row,waiting=1))
        with self.assertRaises(AssertionError):
            check(motion,dict(row,edit_times=[1,3,4]))
