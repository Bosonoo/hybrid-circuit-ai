from pathlib import Path
import random,sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rheostat import bounds,exposed


class Separation(unittest.TestCase):
    def test_rival(self):
        s={(y,r):(y,0,4+r*10-y) for y in range(2) for r in range(2)}
        vals=exposed([s])
        self.assertEqual((vals["ranked"],vals["distinguished"],vals["opens"]),(1,0,1))

    def test_hindsight(self):
        z=bounds([[(0,0,3),(1,1,3)],[(0,2,5),(1,2,4)],[(0,1,-4),(1,1,-5)]])
        self.assertEqual((z["complete"],z["separate"],z["shared"],z["safe"]),(1,2,1,1))

    def test_sweep(self):
        rng=random.Random(46219)
        for j in range(120):
            groups=[[(a%2,rng.randrange(4),rng.randint(-7,7)) for a in range(6)] for _ in range(16)]
            brute=[]
            for t in range(-8,8):
                scores=[[int((l>t)==(y==0)) for y,d,l in g] for g in groups]
                brute.append((sum(map(sum,scores)),sum(map(all,scores))))
            v=bounds(groups)
            self.assertEqual((v["oracle"],v["shared"]),tuple(map(max,zip(*brute))))


if __name__=="__main__":unittest.main()
