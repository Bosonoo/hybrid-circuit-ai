"""Role, invalid response, two wrongs, switched mapping and either-wording controls."""
from pathlib import Path
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import casemap as test
from violin_cases import gold,signature


def data():
    return {("plain",w,j,q):dict(limit=0,answer=signature(gold(j)[q]),prefix=signature(j))
       for j in range(64) for w in test.v.WORDINGS for q in range(8)}


class Cases(unittest.TestCase):
    def test_true(self):
        x=test.panel(data(),"plain","plain")[1]
        self.assertEqual((x["all_accurate"],x["all_joined"],x["all_reverse"],x["all_last"]),(8,8,8,8))
        self.assertEqual(x["sham"],0)

    def test_cancellation(self):
        g=data()
        for q,z in ((3,2),(6,4)):
            g["plain","plain",0,q]["answer"]=signature(gold(z)[q])
        x=test.panel(g,"plain","plain")[1]
        self.assertEqual((x["accurate"],x["joined"],x["cancel"],x["all_either"]),(31,32,1,8))

    def test_unsupported(self):
        g=data()
        g["plain","plain",2,6]["limit"]=1
        g["plain","plain",1,3]["answer"]=signature("other")
        g["plain","plain",3,4]["answer"]=signature("elsewhere")
        x=test.panel(g,"plain","plain")[1]
        self.assertEqual((x["invalid"],x["repair"],x["spoiled"],x["supported"]),(2,1,2,1))
        self.assertEqual(x["all_either"],8)

    def test_broken_snapshot(self):
        g=data()
        g["plain","alternate",1,7]["prefix"]="wrong"
        with self.assertRaises(AssertionError):
            test.panel(g,"plain","plain")


if __name__=="__main__":
    unittest.main()
