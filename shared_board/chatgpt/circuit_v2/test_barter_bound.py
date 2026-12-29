"""Exhaustive small checks on the teacher-forced certificate. No model execution."""
from pathlib import Path
from itertools import product
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import barter_bound as c


class Score(unittest.TestCase):
    def test_accounting(self):
        for wrong in product((0,1,2,3),repeat=4):
            p,g=c.minimum(sum(wrong))
            self.assertLessEqual(p,wrong.count(0))
            self.assertLessEqual(g,sum(not(x or y)for x,y in zip(wrong[::2],wrong[1::2])))
        self.assertEqual(c.minimum(0),(4,2))
        self.assertEqual(c.minimum(4),(0,0))
        with self.assertRaises(AssertionError):c.minimum(-1)

    def test_agreement_until_divergence(self):
        # Same leading digit and a strict prefix are both covered by including stop.
        for x,y in [("13","17"),("1","11"),("15","6")]:
            a,b=x+"#",y+"#"
            pos=next(i for i,(m,n)in enumerate(zip(a,b))if m!=n)
            for prediction in "1234567890#":
                faults=int(prediction!=a[pos])+int(prediction!=b[pos])
                self.assertGreaterEqual(faults,1)
            # Different targets can still both be missed. A low score is inconclusive.
            self.assertNotEqual(a[pos],b[pos])

    def test_twin_and_question_alignment(self):
        events=c.b.lesson(1,1)
        c.primitive(events)
        events[0]["twin"]=0
        with self.assertRaises(AssertionError):c.primitive(events)
        events=c.b.lesson(1,1)
        x=list(events[0]["history"])
        x[6]=x[5]
        events[0]["history"]=tuple(x)
        with self.assertRaises(AssertionError):c.primitive(events)

    def test_windows_exclude_earlier_steps(self):
        data=[dict(answer=20,hit_answer=n)for n in (20,16,15,18)]
        y=c.reduce_group(1,"test",data,"answer",2,4)
        self.assertEqual((y["blind_max"],y["correct"],y["above"],y["equal"],y["below"]),(48,49,1,1,1))
        self.assertEqual((y["min_pairs"],y["min_worlds"]),(2,0))


if __name__=="__main__":unittest.main()
