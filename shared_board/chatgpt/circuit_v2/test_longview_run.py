import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from longview_run import (Intervention,check_intervention,manipulate,DECIDE,fingerprint,
                         tasks,ARMS,VIEWS,plan,MODES)


class Empty:
    def decode(self,x):
        return ""

    def net(self,ids,state):
        return None,state


def before():
    value=torch.arange(1536).float().reshape(12,128)
    return ((value[:,:7],value[:,:8]),(value.clone(),value+1,torch.zeros(12,1),torch.ones(12,1)))


class Change(unittest.TestCase):
    def test_only_trace(self):
        s=before()
        self.assertEqual(fingerprint(s),fingerprint(manipulate(s,"sham")))
        other=manipulate(s,"swap")
        self.assertEqual(fingerprint(s),fingerprint(manipulate(other,"swap")))
        self.assertTrue(torch.equal(other[-1][0][0],s[-1][0][1]))
        self.assertTrue(torch.equal(other[-1][1],s[-1][1]))
        self.assertEqual(int(manipulate(s,"erase")[-1][0].abs().sum()),0)

    def test_stopped(self):
        x=Intervention(Empty(),"swap")
        s=before()
        for k in range(DECIDE):
            ids=torch.full((12,1),77,dtype=torch.long)
            if k==DECIDE-1:
                ids[4]=3
            if k==2:
                ids[2]=3
            _,v=x.net(ids,s)
            if k<DECIDE-1:
                self.assertIs(v,s)
        self.assertEqual(x.report["different"],10)
        self.assertTrue(torch.equal(v[-1][0][[2,4]],s[-1][0][[2,4]]))
        self.assertTrue(torch.equal(v[-1][0][[3,5]],s[-1][0][[2,4]]))
        self.assertEqual(x.report["live"],10)

    def test_continuation(self):
        short=dict(draft=dict(ids=[15]*95))
        old=dict(draft=dict(ids=[14]*96+[5]))
        new=dict(draft=dict(ids=[14]*96+[8]))
        check_intervention([short,old],[short,new],"erase")
        with self.assertRaises(AssertionError):
            check_intervention([short,old],[short,new],"sham")
        with self.assertRaises(AssertionError):
            check_intervention([old],[short],"swap")

    def test_config(self):
        self.assertEqual(tasks("original","names"),("untouched",))
        self.assertEqual(tasks("fade","names"),MODES)
        self.assertTrue("earlier" in tasks("steady","all"))
        self.assertNotIn("swap",tasks("original","all"))
        self.assertEqual(plan(ARMS[0],2,VIEWS[0],{})["seed"],2)


if __name__=="__main__":
    unittest.main()
