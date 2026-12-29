"""A shared task name or answer never suffices for evidence reuse."""
from pathlib import Path
from unittest.mock import patch
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hourglass_counts as c


class Invariants(unittest.TestCase):
    def test_identity(self):
        a=dict(seed=1,pack="opening",deck="b",study="c",fits="d",steps="e",tests="f")
        b=dict(a,pack="returning")
        self.assertTrue(c.overlap(a,b))
        for k in c.COLUMNS:self.assertFalse(c.overlap(a,{**b,k:"different"}))
        for k in ("seed","deck","study"):
            self.assertRaises(AssertionError,c.overlap,a,{**b,k:"different"})
        self.assertRaises(AssertionError,c.overlap,a,a)

    def test_selection(self):
        samples={k:[dict(seed=i,value=k+str(i))for i in (1,2)] for k in c.RAW[1:]}
        table={k:[v[1]]if k in c.COLUMNS else v[:]for k,v in samples.items()}
        table["runs"]=[dict(seed=i+1,reuse=int(i==0),
               **{k:c.pin([v[i]])for k,v in samples.items()}) for i in (0,1)]
        def read(k,p):
            self.assertEqual(p,"pendulum")
            return samples[k]
        with patch.object(c,"rows",read):
            expected=dict(runs=table["runs"],**samples)
            self.assertEqual(c.resolve(table),expected)
            for k in c.COLUMNS:
                self.assertRaises(AssertionError,c.resolve,{**table,k:samples[k]})
                self.assertRaises(AssertionError,c.resolve,{**table,k:[]})
                bogus=[dict(table["runs"][0]),table["runs"][1]]
                bogus[0][k]=c.pin([samples[k][1]])
                self.assertRaises(AssertionError,c.resolve,dict(table,runs=bogus))


if __name__=="__main__":unittest.main()
