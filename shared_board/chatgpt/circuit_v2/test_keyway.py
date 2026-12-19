"""Generated frames only. No local model, fonts or live device required."""
import unittest
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keyway_world as sim
import keyway_cell as cell
import even_run as ev


def synthetic():
    atlas=np.random.default_rng(11).integers(0,256,size=(6,95,16,8),dtype=np.uint8)
    atlas[:,0]=0
    x=cell.normal(atlas[:2]).T.copy()
    return atlas,x


class TestPhysicalWriter(unittest.TestCase):
    def test_layout_change_rotates_only_appearance(self):
        bank,w=synthetic()
        for case in list(sim.trials(45402))[:48:7]:
            left,right=(sim.Screen(bank,case,exchange=v) for v in (False,True))
            self.assertEqual(left.mapping,right.mapping)
            self.assertEqual(left.spots,right.spots)
            labels=cell.line(w,left.frame(),68)
            self.assertEqual("".join(chr(c+32) for c in labels),case["phrase"])
            keys=[]
            for world in (left,right):
                frame=world.frame()
                loc=cell.lattice(frame)
                np.testing.assert_array_equal(loc,np.array(world.spots))
                observed=cell.symbols(w,frame,loc)
                self.assertEqual(len(set(observed)),50)
                keys.append(observed)
            self.assertEqual(int((keys[0]!=keys[1]).sum()),48)

    def test_shift_changes_visible_symbols(self):
        bank,w=synthetic()
        surface=sim.Screen(bank,next(sim.trials()))
        loc=cell.lattice(surface.frame())
        low=cell.symbols(w,surface.frame(),loc)
        surface.shift=surface.changed=True
        high=cell.symbols(w,surface.frame(),loc)
        self.assertEqual(sorted(set(low)|set(high)),list(range(97)))

    def test_visible_motion_and_release(self):
        bank,w=synthetic()
        surface=sim.Screen(bank,next(sim.trials()))
        surface.x,surface.y=390.,142.
        surface.step(np.array([0.,0.,.65]))
        pos,held=cell.locate(surface.frame())
        np.testing.assert_array_equal(pos,[390,142])
        self.assertTrue(held)
        self.assertEqual(cell.colour(surface.frame()),0)
        surface.step(np.array([0.,0.,.35]))
        self.assertEqual(cell.colour(surface.frame()),1)
        surface.withdrawn=surface.changed=True
        self.assertEqual(cell.colour(surface.frame()),-1)

    def test_late_is_indistinguishable_until_visible(self):
        bank,w=synthetic()
        case=dict(next(sim.trials()),phrase="b",drop=True)
        a=sim.Screen(bank,case)
        b=sim.Screen(bank,dict(case,drop=False,delay=16))
        a.focus=b.focus=True
        a.click(1)
        b.click(1)
        self.assertNotEqual(a.pending,b.pending)
        self.assertEqual(a.dropped,1)
        for _ in range(16):
            np.testing.assert_array_equal(a.frame(),b.frame())
            a.step(np.zeros(3))
            b.step(np.zeros(3))
        self.assertFalse(np.array_equal(a.frame(),b.frame()))
        self.assertEqual(b.text,"b")
        self.assertEqual(a.text,"")

    def test_input_does_not_depend_on_hidden_instruction(self):
        atlas,w=synthetic()
        case=next(sim.trials())
        one=sim.Screen(atlas,case)
        a=object.__new__(cell.Writer)
        a.w=w
        a.p={"out.weight":np.zeros((3,7))}
        old=a.initial()
        left=a.route(one.frame(),old)
        one.mapping=list(reversed(one.mapping))
        one.case["phrase"]="hidden"
        right=a.route(one.frame(),old)
        for x,y in zip(left,right):
            np.testing.assert_array_equal(x,y)

    def test_reorder_restores_unequal_length_segments(self):
        rows=torch.arange(4,dtype=torch.float32)
        mask=torch.tensor([[1,1,1],[0,1,1],[0,0,1],[1,1,1]],dtype=torch.bool)
        order=torch.tensor([1,0,3,2])
        indices=rows[:,None].expand(-1,3)
        with torch.no_grad():
            features=indices[order][mask[order]][:,None]
            a,b,f=ev.reorder((rows[order],rows[order].double(),features),order,mask)
            self.assertTrue(torch.equal(a,rows) and torch.equal(b,rows.double()))
            self.assertTrue(torch.equal(f[:,0],indices[mask]))
