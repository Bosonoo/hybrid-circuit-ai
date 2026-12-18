"""A pooling phase changes the search and must never change the label."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
from fit_frame import calibrate
from pane_sizes import joint_view
from pane_trial import classify
import pane_world as desk
from phase_probe import quartet,native
from phase_field import compare
from read_reply import conversation
from contract import rest


class Phase(unittest.TestCase):
    def test_conflict_controls(self):
        self.assertEqual(classify("duplicate125"),(160,"nearest","duplicate"))
        self.assertEqual(classify("duplicate150"),(192,"nearest","duplicate"))
        self.assertEqual(classify("twins125"),(160,"bilinear","duplicate"))
        self.assertEqual(classify("bilinear125"),(160,"bilinear","single"))

    def test_same_words_and_power(self):
        marker,_=calibrate(1)
        owner=desk.Owner("cpu")
        page=owner.image(conversation(4)[0][0],114161)
        hand=rest(torch.tensor([[76.,124.]]).repeat(4,1))
        for duplicate in (False,True):
            scene,target=desk.board(page,114161,"duplicate" if duplicate else "single",160)
            viewed,actual=quartet(scene,target,0,20,duplicate)
            self.assertTrue(torch.equal(viewed.walls[1:],viewed.walls[0].expand(3,-1)))
            self.assertEqual((actual-actual[:1]).tolist(),[[0,0],[1,0],[0,1],[1,1]])
            light=desk.reveal(viewed.frame,viewed,hand,"nearest").mean(1,keepdim=True)
            old,new=compare(light,marker)
            self.assertTrue(torch.equal(old,joint_view(light,marker)))
            self.assertTrue(torch.equal(new,compare(light,marker,(3,))[0]))
            self.assertTrue((native(light,actual,20,marker)>.96).all())
            self.assertEqual(new[:,5].tolist(),[float(not duplicate)]*4)
            if not duplicate:
                self.assertTrue(torch.equal(actual,new[:,:2].long()))


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
