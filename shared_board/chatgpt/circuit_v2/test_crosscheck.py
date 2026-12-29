"""Public checks of crossed requests, competing choices and thresholds."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosscheck_cases as e
import crosscheck_counts as study


def option(winner):
    p=[0]*4
    p[winner]=study.UNIT
    return dict(zip(study.NAMES,p),order=winner,second=(winner+1)%4,read=6,depth=1,verb=2,cue=2)


class Tests(unittest.TestCase):
    def test_grid(self):
        stamps=[]
        for i in (1,2,3):
            stamps.append(e.proof(i))
            self.assertEqual([n for n in range(144)if e.fork(i,n)], list(range(0,96,4)))
            for j in range(24):
                t=e.branches(i,j)[12:]
                for k in range(0,len(t),4):
                    first,quiet,alt,other=t[k:k+4]
                    self.assertEqual(first[6]+e.STOP,quiet[6])
                    self.assertEqual(alt[6]+e.STOP,other[6])
                    self.assertEqual(first[7],alt[7])
                    a,b=(x[6].split()for x in (first,alt))
                    self.assertEqual([m for m,(x,y)in enumerate(zip(a,b,strict=True))if x!=y],[first[7]])
        self.assertEqual(len(set(stamps)),1)

    def test_counts(self):
        a,b,c=option(0),option(2),option(1)
        self.assertEqual(study.pair({1:a,0:b}),(b,a))
        with self.assertRaises(AssertionError):study.pair({0:c})
        values=study.rate(1,"cell",0,0,0,0,[(a,b),(b,c),(b,a)])
        self.assertEqual((values["removed"],values["introduced"],values["net"]),(2,1,1))
        self.assertEqual((values["old_near"],values["alt_silent"]),(2,1))
        with self.assertRaises(AssertionError):study.score(dict(a,order=3))
        with self.assertRaises(AssertionError):study.score(dict(a,near=50000))

    def test_all_cells(self):
        def score(effects):
            return study.decision([dict(noun=k//2,form=k%2,n=24,stop=0,
                              removed=r,introduced=v,net=r-v)for k,(r,v)in enumerate(effects)])
        self.assertEqual(score([(18,1)]*4),1)
        self.assertEqual(score([(18,1)]*3+[(18,2)]),0)
        self.assertEqual(score([(18,1)]*3+[(17,0)]),0)
        self.assertEqual(score([(24,0)]*3+[(1,1)]),0)


if __name__=="__main__":unittest.main()
