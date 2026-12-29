"""SWIVEL. Test role exchange before any optimisation."""
from pathlib import Path
from collections import Counter
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import swivel_cases as cases
from swivel_material import STAMP


class Exchange(unittest.TestCase):
    def test_separated(self):
        for i,key in enumerate(STAMP,1):
            self.assertEqual(cases.pin(cases.audit(i)),key)

    def test_role_transfer(self):
        for k in range(128):
            src,move,voice=[cases.batch(1,k,a)for a in cases.ARMS]
            for j,(s,y)in enumerate(src):
                m,p=move[j]
                v,q=voice[j^(j>=8)]
                self.assertEqual(y,p)
                self.assertEqual(y^(j>=8),q)
                self.assertEqual(s.split('"')[1::2],v.split('"')[1::2])
                self.assertEqual(m.split('"')[::2],v.split('"')[::2])
                self.assertEqual(Counter(cases.words(s)),Counter(cases.words(m)))

    def test_every_mirror(self):
        for n,(_,punct,match)in enumerate(cases.CROSS):
            groups=cases.block(n)
            for j,(opening,family,side)in enumerate(cases.DESIGN):
                self.assertEqual(cases.DESIGN[j^1],(opening,family,1-side))
                for r,s in enumerate(groups[j]):
                    twin=groups[j^1][r^(3 if match=="conflict"else 2)]
                    self.assertNotEqual(s,twin)
                    self.assertEqual(s.split('"')[1::2],twin.split('"')[1::2])
                    self.assertEqual(Counter(cases.words(s)),Counter(cases.words(twin)))
                    self.assertEqual(s.count(',"'),int(punct=="comma"))

    def test_legacy(self):
        for p in cases.prior.PANELS:
            self.assertEqual(cases.prompts(p),cases.prior.lines(p))
        self.assertEqual(cases.prompts("solo"),cases.prior.solo())


if __name__=="__main__":unittest.main()
