from pathlib import Path
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from doors import check,limit,per_pair,recount,ROOT,encode,LEVEL


class TestCeiling(unittest.TestCase):
    def test_no_mass(self):
        z=limit((0.,0.,1.,0.),1,1)
        self.assertEqual((z["no_support"],z["kept"],z["free"]),(1,0,1))

    def test_only_wait_can_move(self):
        q=limit((.45,.0,.5,.05),0,1)
        self.assertEqual(q["free"],0)
        p=limit((.1,.0,.85,.05),0,1)
        self.assertEqual((p["kept"],p["free"]),(1,1))

    def test_cannot_make_an_exact_word_on_the_wrong_source(self):
        self.assertEqual(limit((0.,.95,0.,.05),0,1)["kept"],0)
        self.assertEqual(limit((0.,.95,0.,.05),1,0)["kept"],1)
        self.assertEqual(limit((0.,.45,.1,.45),1,1)["kept"],0)

    def test_round_in_favour(self):
        p=limit((0.,LEVEL-.000001,.0,1-LEVEL+.000001),1,0)
        self.assertEqual((p["kept"],p["thin"]),(1,1))

    def test_envelope_against_grid(self):
        for w,c,f in ((0,.11,.67),(.02,.32,.35),(.08,.01,0),(.98,0,.01),(.35,.01,.0)):
            hold=1-w-c-f
            for direct,offered in ((1,0),(0,1),(1,1),(0,0)):
                result=limit((w,c,hold,f),direct,offered)
                best=0
                for i in range(21):
                    for j in range(11):
                        alpha,share=i/20,j/10
                        delta=alpha*(hold*share-(c+f)*(1-share))
                        score=max(direct*(c+delta*c/(c+f)),offered*(f+delta*f/(c+f)))
                        best=max(best,score)
                self.assertEqual(result["kept"],int(best+.00001>=LEVEL))

    def test_wrong_route(self):
        rec={"old"+str(i):x for i,x in enumerate((0,.2,.2,.6))}
        rec.update(now0=0,now1=.8,now2=0,now3=.2,first=1)
        with self.assertRaises(AssertionError):
            check(rec)

    def test_public(self):
        for k,v in recount().items():
            self.assertEqual(encode(v),(ROOT/"metrics"/(k+".csv")).read_bytes().replace(b"\r\n",b"\n"))


if __name__=="__main__":
    unittest.main()
