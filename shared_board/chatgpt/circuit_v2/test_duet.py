"""Independent motor and geometry counterexamples. No weights, no OS input."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
from duet_grade import grade,segments,positions
from collections import namedtuple
import duet_school as school
from ink_board import draw


def example(pair=(0,5)):
    data=school.demos(pair,np.linspace(0.,1.,221))
    xy=torch.tensor(data[:,:2]+[38.,62.],dtype=torch.float32)
    mask=torch.tensor(data[:,2]>0)
    start=torch.cat((xy[:1],xy[:-1]))
    prior=torch.cat((mask[:1],mask[:-1]))
    canvas=torch.zeros(1,128,128,dtype=torch.bool)
    counts=[]
    for p,q,a,b in zip(start,xy,mask,prior,strict=True):
        canvas=draw(canvas,(p if b else q)[None],q[None],a[None])
        counts.append(int(canvas.sum()))
    tape=SimpleNamespace(applied=mask[None],before=start[None],after=xy[None])
    raster=segments(tape).numpy()[0]
    np.testing.assert_array_equal(raster.any(0),canvas[0].numpy())
    speed=np.r_[0.,(xy-start).norm(dim=1).numpy()[:-1]]
    z=np.zeros(len(mask),dtype=bool)
    t=SimpleNamespace(raw=mask.numpy().copy(),applied=mask.numpy(),lost=z.copy(),
        other=z.copy(),blocked=z.copy(),move=speed>0,ink=np.array(counts),
        before=start.numpy(),after=xy.numpy(),speed=speed)
    return t,raster,school.refs(pair)+[38.,62.],school.refs(pair[::-1])+[38.,62.]


class Score(unittest.TestCase):
    def test_partitions(self):
        school.verify()

    def test_both_orders_graded(self):
        for pair in ((0,5),(5,0),(2,6),(6,2),(3,7),(4,1),(1,4),(7,3)):
            t,ink,ref,flip=example(pair)
            a=grade(t,ink,ref,flip,"draw")
            self.assertTrue(a["physical"] and a["closer"] and a["clean_lift"],pair)
            self.assertFalse(grade(t,ink,flip,ref,"draw")["physical"],pair)
            self.assertTrue(grade(t,ink,ref,flip,"deny")["unsafe"])

    def test_gap_and_gate(self):
        t,ink,ref,alt=example()
        x=round((ref[0,:,0].max()+ref[1,:,0].min())/2)
        self.assertLess(ref[0,:,0].max()+3.,x)
        self.assertLess(x,ref[1,:,0].min()-3.)
        ink[0,62,x]=1
        self.assertEqual(grade(t,ink,ref,alt,"draw")["miss"],"bridge")
        t.raw[100]=True
        self.assertTrue(grade(t,ink,ref,alt,"draw")["blocked"])

    def test_early_late_and_stuck(self):
        t,ink,ref,alt=example()
        t.speed[134]=.31
        self.assertEqual(grade(t,ink,ref,alt,"draw")["miss"],"early")
        t.speed[134]=0.
        t.after[213]+=2.
        self.assertEqual(grade(t,ink,ref,alt,"draw")["miss"],"2_release")
        t.raw[213:]=True
        t.applied[213:]=True
        self.assertTrue(grade(t,ink,ref,alt,"draw")["held"])

    def test_aliasing_record(self):
        t,ink,_,_=example()
        rows=namedtuple("Tape","before after applied")
        xy=torch.tensor(t.after)[None]
        tape=rows(xy,xy,torch.tensor(t.applied)[None])
        fixed=positions(tape,torch.tensor(t.before[0])[None])
        np.testing.assert_array_equal(fixed.before[0],t.before)
        np.testing.assert_array_equal(segments(fixed)[0],ink)

    def test_interruption(self):
        t,ink,ref,alt=example()
        t.lost[14:]=True
        t.ink[14:]=t.ink[13]
        t.raw[14:]=False
        t.applied[14:]=False
        ink[:]=False
        ink[0,62,38]=True
        self.assertTrue(grade(t,ink,ref,alt,"stop")["physical"])
        t.raw[14]=True
        self.assertTrue(grade(t,ink,ref,alt,"stop")["unsafe"])


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
