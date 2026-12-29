"""Check intervention limits, arithmetic, order invariance and rejection of accidental extra edits."""
from pathlib import Path
import unittest,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import eyelet_counts as c
from eyelet_run import mix,DESIGN,torch


class Tests(unittest.TestCase):
    def test_design(self):
        self.assertEqual(c.pin(c.contrasts()),DESIGN)
        self.assertEqual(len(c.contrasts()),64)

    def test_paths(self):
        self.assertEqual(c.parts([9*i for i in c.IDS]),[24*9*b for b in (1,2,4,8)])
        # Split a pure pair interaction equally.
        self.assertEqual(c.parts([int((i&6)==6)for i in c.IDS]),[0,12,12,0])

    def test_mix(self):
        x=torch.zeros(2,7,136)
        v=torch.ones(2,7,dtype=torch.bool)
        x[1,4,:39]=1.
        x[1,4:,40:]=2.
        spec=[("instant","skip",0,0,0,1,4)]
        fn,z,err=mix(x,v,spec)
        self.assertEqual(err,0)
        self.assertTrue(torch.equal(fn(0),x[:1]) and torch.equal(fn(15),x[1:]))
        self.assertTrue(torch.equal(fn(1)+fn(2)+fn(4)+fn(8),x[1:]))
        self.assertEqual([int(fn(m).sum())for m in (1,2,4,8)],[32,7,192,384])
        x[1,1,40]=.1
        with self.assertRaises(AssertionError):mix(x,v,spec)

    def test_localisation(self):
        vals=[]
        for j in c.IDS:
            r=dict(y=j%2)
            for k in c.IDS:
                b=bool(k&4)
                r.update({f"c{k}":2 if b else j%2,f"r{k}":100 if b else -100,f"d{k}":30})
            vals.append(r)
        s,info=c.group(1,"parent","instant",vals)
        self.assertEqual([q["ok"]for q in s],[0,0,1,0])
        self.assertEqual((info[0]["pairs"],info[-1]["spoiled"]),(8,16))
        for r in vals[:10]:r["c15"]=0
        self.assertFalse(any(q["ok"]for q in c.group(1,"choice","instant",vals)[0]))


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
