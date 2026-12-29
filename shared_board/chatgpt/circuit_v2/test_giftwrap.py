from pathlib import Path
import unittest,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giftwrap as c


def replies(invert=False):
    a=[]
    for q in c.exam.all_cases():
        for k,goal in zip(c.ACT,q["answers"],strict=True):
            correct=c.pin(c.tidy(goal))
            val=correct
            if invert and k in c.FOCUS:
                other=c.exam.world(*c.exam.key(q)[:-1],1-q["rev"])
                val=c.pin(c.tidy(other["answers"][c.ACT.index(k)]))
            a.append(dict(panel=q["panel"],j=q["j"],rev=q["rev"],voice=q["voice"],first=q["first"],
                     kind=k,ok=int(val==correct),target=correct,symbol=val,sent=int(k!="silent"),
                     ended=1,bad=0,base=val,initial=val))
    return c.evaluate({(1,"test"):a})


class Follow(unittest.TestCase):
    def test_patterns(self):
        for p,name in c.CODE.items():
            self.assertEqual(c.classify(["ab"[x]for x in p],["a","b"]),(name,4))
        self.assertEqual(c.classify(["a",None,"b","b"],["a","b"]),("outside",3))
        self.assertEqual(c.classify([0,0,1,1],[0,1]),("other",4))

    def test_relationships(self):
        a=replies()
        self.assertTrue(all(x["whole"]==24 and x["both_whole"]==12 for x in a["orders"]))
        self.assertTrue(all(r["changed"]==r["n"]*r["demand"] for r in a["contrasts"]))
        self.assertEqual(len(a["contrasts"]),42)

    def test_opposite_roles(self):
        a=replies(True)
        self.assertTrue(all(q["reversed"]==24 and q["correct"]==0 for q in a["summary"]))
        self.assertTrue(all(q["quantities"]==24 and q["counted"]==0 for q in a["orders"]))


if __name__=="__main__":unittest.main()
