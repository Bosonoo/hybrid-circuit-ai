"""Identity, no peeking, transfer balance and the constant arm."""
from pathlib import Path
import sys
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import sidelightr_cell as cell
from sidelight_cell import strength


class Reader:
    def __init__(self):
        self.net=self
        self.embedding=self
        self.weight=torch.eye(4096,80)

    def decode(self,x):
        return " XYZ"


class Tests(unittest.TestCase):
    def test_deck(self):
        d=cell.decks()
        self.assertEqual(cell.task.lock(),"6b4c92f0503fee52f71b9f92d7361a29ae4ef3d204c1c470723b9514e30e2e79")
        self.assertEqual(len(d["alternate"]),48)
        self.assertEqual(sum(x["target"] for x in d["alternate"]),24)
        self.assertEqual(sum(x["text"]!=y["text"] for x,y in zip(d["alternate"],d["blind"])),36)

    def test_signals(self):
        mask=torch.zeros(4096,dtype=torch.bool)
        mask[8:48]=True
        r=cell.pins(Reader(),mask)
        self.assertEqual(set(r[1][mask].argmax(-1).tolist()),set(range(8,48)))
        p=torch.zeros(2,4096)
        p[0,8]=1000
        p[1,9]=1000
        f,a=cell.signals(p,mask,r,"original")
        self.assertTrue(torch.equal(f[0],f[1]))
        g,b=cell.signals(p,mask,r,"lexical")
        self.assertTrue(torch.equal(f,g[:,:14]))
        self.assertTrue(torch.equal(a,b))
        self.assertFalse(torch.equal(g[0],g[1]))
        p[:,1]=50000
        self.assertTrue(torch.equal(g,cell.signals(p,mask,r,"lexical")[0]))

    def test_one(self):
        s=strength(torch.ones(1,78,dtype=torch.float64),[10000.]*79)
        self.assertEqual(float(s[0]),1.)
        self.assertFalse(bool(s.gt(1.).any()))


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
