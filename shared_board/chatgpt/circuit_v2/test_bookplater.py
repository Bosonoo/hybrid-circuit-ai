"""Tests for alignment, identical controls and the held-out menu check."""
from pathlib import Path
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookplater_cases as c
import bookplater_train as tr
import bookplater_run as runner
from bookplate_align import align,ORIGINAL


class Port:
    def encode(self,x):
        text="".join(chr(a+32) for a in x)
        return [ord(a) for a in text]


class Label(unittest.TestCase):
    def test_standalone_space(self):
        example=dict(body="I saw Vel.",value="Vel")
        ids=[7,*map(ord,example["body"]),7]
        a,w=ORIGINAL(Port(),example,ids)
        b,x=align(Port(),example,ids)
        self.assertEqual((a+1,w[1:]+[0]),(b,x))
        self.assertEqual(x[:4],[86,101,108,3])
        example["body"]="Vel was here."
        ids=[7,*map(ord,example["body"]),7]
        self.assertEqual(ORIGINAL(Port(),example,ids),align(Port(),example,ids))

    def test_same_lessons(self):
        self.assertEqual(c.lock(),tr.LOCK)
        for i in range(1,4):
            a,b=c.earlier(i)
            d,e=c.practice(i)
            self.assertEqual(b,e)
            self.assertEqual([q["intent"] for q in a],[q["intent"] for q in d])
            self.assertEqual(sum(p==q for p,q in zip(a,d)),768)
            self.assertEqual(len({q["group"] for q,r in zip(a,d) if q!=r}),256)

    def test_held_pairs(self):
        test=list(c.trials())
        self.assertEqual(len(test),192)
        for j in range(48):
            group=test[j*4:j*4+4]
            self.assertEqual([v["intent"] for v in group],[0,1,2,3])
            self.assertEqual({v["group"] for v in group},{j})
            self.assertTrue(all(c.SUBJECTS[j%6] in v["prompt"] for v in group))
            self.assertLessEqual(max(len(v["prompt"]) for v in group),72)
        self.assertEqual(len({c.testing(j)["scene"] for j in range(48)}),48)

    def test_base(self):
        self.assertEqual(tr.fit,tr.original.fit)
        self.assertEqual(runner.history,__import__("bookplate_run").history)
        self.assertEqual(runner.file_groups,__import__("bookplate_run").file_groups)
        self.assertEqual(runner.menu,__import__("bookplate_run").menu)
        self.assertEqual(tr.original.THRESHOLD,tr.THRESHOLD)
        self.assertTrue(tr.original.answer is ORIGINAL)


if __name__=="__main__":
    unittest.main()
