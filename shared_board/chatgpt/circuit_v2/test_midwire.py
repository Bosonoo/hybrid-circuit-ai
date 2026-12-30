"""MIDWIRE. Frozen test-oracle and gate checks before the new fits."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import midwire_grade as g


class Rules(unittest.TestCase):
    def setUp(self):
        self.y=g.truth()
        self.n=8
        self.base=list(self.y)
        self.base[19]="aac"
        self.base=tuple(self.base)
        self.scan={n:self.y if n<8 else self.base for n in range(6,25)}
        self.masks={(8,32):self.y,(8,4095-32):self.base}

    def test_nstar(self):
        self.assertEqual(g.first_bad(self.scan,self.y),8)
        self.scan[6]=self.base
        self.assertEqual(g.first_bad(self.scan,self.y),8)
        self.assertEqual(g.score(self.scan,self.masks,self.y,8,5)["event"],0)
        self.assertEqual(g.first_bad({n:self.y for n in self.scan},self.y),0)

    def test_true(self):
        t=g.score(self.scan,self.masks,self.y,8,5)
        self.assertTrue(t["event"] and t["clean"] and t["reverse"])
        self.assertEqual((t["repaired"],t["spoiled"]),(1,0))
        self.masks[8,4095-32]=self.y
        t=g.score(self.scan,self.masks,self.y,8,5)
        self.assertTrue(not t["event"] and t["through"])

    def test_ties(self):
        self.scan[8]=self.base[:19]+("axc",)+self.base[20:]
        t=g.score(self.scan,self.masks,self.y,8,5)
        self.assertTrue(t["weak"] and not t["sole"] and not t["event"])
        self.scan[8]=self.base
        self.masks[8,4095-32]=self.y[:19]+("axa",)+self.y[20:]
        self.assertEqual(g.score(self.scan,self.masks,self.y,8,5)["reverse"],1)

    def test_spoil(self):
        self.masks[8,32]=self.y[:-1]+("aax",)
        t=g.score(self.scan,self.masks,self.y,8,5)
        self.assertTrue(t["weak"] and not t["clean"] and not t["event"])
        self.assertEqual(t["spoiled"],1)

    def test_threshold(self):
        counts=[3]*12
        counts[5]=6
        self.assertEqual(g.gate(counts),(1,3))
        counts[11]=4
        self.assertEqual(g.gate(counts),(0,4))
        counts=[1]*12
        counts[5]=5
        self.assertEqual(g.gate(counts),(0,1))

    def test_tape(self):
        y=g.long_cases()
        rows={(j,):dict(unbroken=12,truth=s,picked=s) for j,s in enumerate(y)}
        self.assertEqual(g.grade_long(rows,y)["complete"],128)
        rows[8,]["picked"]="x"+y[8][1:]
        rows[8,]["unbroken"]=10
        self.assertEqual(g.grade_long(rows,y),dict(correct=1535,complete=127,continual=1534))

    def test_discovery(self):
        fixed=g.records("mass_scan")
        for seed in range(1,4):
            archive=g.records("mass_gates_%d"%seed)
            for a in g.ARMS:
                scan={int(r["n"]):g.decode(r) for r in fixed
                      if int(r["seed"])==seed and r["arm"]==a}
                n=g.first_bad(scan,self.y)
                if (seed,a)==(2,"tied"):
                    self.assertNotEqual(scan[6],self.y)
                    self.assertEqual(n,7)
                    continue
                choices={int(r["case"]):r for r in archive
                         if r["arm"]==a and int(r["n"])==n}
                mask={}
                for t in g.TAPS:
                    for k in (1<<t,g.M^(1<<t)):
                        mask[n,k]=tuple(choices[j]["open"][k%16]+choices[j]["first"][k%256]
                                        +choices[j]["second"][k] for j in range(36))
                g.check_anchors(scan,mask)
                self.assertEqual(g.score(scan,mask,self.y,n,5)["event"],1)


if __name__=="__main__":
    unittest.main()
