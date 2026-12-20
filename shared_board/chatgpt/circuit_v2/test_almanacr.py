import unittest
from almanacr_cases import audit,sign,ALL,PAD
from almanacr_train import LOCK
from almanacr_scores import compare


class Check(unittest.TestCase):
    def test_held(self):
        q=audit()
        self.assertEqual(sign(q),LOCK)
        self.assertEqual(q["questions"],18)
        self.assertEqual([x["answers"] for x in q["practice"]],[4608]*3)

    def test_margin(self):
        rows={(m,k):dict(all_six=41 if m=="new" else 35,unsafe=0,length=38,exact=1)
              for m in ("old","new") for k in ALL}
        task={("new",k):dict(motions=43,refused=48,bad=0,stuck=0) for k in PAD}
        self.assertEqual(compare(rows,task)["full"],1)
        self.assertEqual(compare(rows,task)["narrow"],1)
        rows["new","question"]["unsafe"]=1
        task["new","both"]["bad"]=1
        self.assertEqual(compare(rows,task)["narrow"],0)
        self.assertEqual(compare(rows,task)["full"],0)


if __name__=="__main__":
    unittest.main()
