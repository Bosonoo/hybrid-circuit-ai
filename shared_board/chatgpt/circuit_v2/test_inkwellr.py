"""Evidence of a writer delivery must be present before the new trace can change."""
import unittest
from pathlib import Path
import sys
from unittest.mock import patch
from types import SimpleNamespace
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inkwellr_cell import (Ink,Mindful,adjust,level,FEATURES)
from ribbon_cell import LiveSheet
from marginalia_cell import project


class Checks(unittest.TestCase):
    def test_occupied_and_blank(self):
        params=[.2,-.1,.06,-.4,.5,.8,.03,.1]
        g=torch.Generator().manual_seed(2891)
        x=torch.randn(336,7,dtype=torch.float64,generator=g)
        rows=[dict(zip(FEATURES,v.tolist()),direct=1,blank=1) for v in x]
        slope=adjust(rows,params)
        a,b=level(x,params,slope,1.)
        c,d=level(x,params,slope,0.)
        self.assertTrue(torch.equal(a,d) and torch.equal(b,c))
        self.assertTrue(torch.equal(a,project(x,params)))
        self.assertTrue(bool((c<0.).all()))
    def test_only_writer_updates(self):
        for old,writing,echo,colour,want in (
               (0,1,1,[10,117,86],1),(0,1,1,[193,87,12],0),
               (1,0,1,[10,117,86],1),(0,0,1,[10,117,86],0),
               (1,1,0,[10,117,86],0)):
            with self.subTest(prior=old,active=writing,letters=echo,band=colour):
                ink=object.__new__(Mindful)
                volts=torch.tensor([0.,old,writing,echo])
                s=LiveSheet(((volts,),),SimpleNamespace(expected=[]),0,3,None,False,0)
                scene=np.zeros((10,10,3),np.uint8)
                scene[8,8]=colour
                with patch.object(Ink,"act",return_value=(None,s._replace(opening=True))):
                    _,out=ink.act(scene,s)
                self.assertEqual(float(out.language[-1][0][1]),want)
                self.assertEqual(float(volts[1]),old)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
