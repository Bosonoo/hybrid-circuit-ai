from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from almanac_cell import Timeline,WIDTH,LIGHT
from comma import design,one_tick


class Test(unittest.TestCase):
    def test_layout(self):
        for mark in design.MARKS:
            scenarios=design.scenes(mark)
            assert len(scenarios)==48
            for row in scenarios:
                self.assertEqual(row["permits"],[1,0,0,1,0,0])
                self.assertTrue(all(x==row["actual"] for x in row["answers"]))
                self.assertEqual(row["questions"],design.questions(mark))
        self.assertEqual([design.curriculum(i)["punctuation"] for i in (1,2,3)],[0,0,0])

    def test_last(self):
        torch.manual_seed(23599)
        torch.set_num_threads(1)
        model=Timeline()
        x=torch.randn(4,6,LIGHT)
        s=torch.randn(4,6,WIDTH)
        mask=torch.ones(4,6,dtype=torch.bool)
        sites=torch.full((4,),5)
        y,g=one_tick(model,x,mask,s,sites)
        self.assertTrue(torch.equal(model.receive(x,mask,s),y))
        z,h=one_tick(model,x,mask,s,sites,[1])
        self.assertTrue(torch.equal(g,h))
        keep=[0,2,3,4,5]
        self.assertTrue(torch.equal(y[:,keep],z[:,keep]))
        self.assertFalse(torch.equal(y[:,1],z[:,1]))
        mask[:,-1]=False
        self.assertTrue(torch.equal(z[:,1],model.receive(x,mask,s)[:,1]))

    def test_other_positions(self):
        torch.manual_seed(998)
        s=torch.randn(10,6,WIDTH)
        x=torch.randn(10,6,LIGHT)
        model=Timeline()
        for shift in (-1,0,1):
            where=torch.randint(1,5,(10,))
            all_on=torch.ones(10,6,dtype=torch.bool)
            z,_=one_tick(model,x,all_on,s,where,[0,1,2,3],shift)
            all_on[torch.arange(len(x)),where+shift]=False
            self.assertTrue(torch.equal(z[:,:4],model.receive(x,all_on,s)[:,:4]))

if __name__=="__main__":
    unittest.main()
