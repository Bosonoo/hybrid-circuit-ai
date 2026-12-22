from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreleaf_cases as c
from foldback_cases import excerpt


class Check(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(len(c.seal()),64)
        self.assertEqual(c.REPLAY,(("return",0),("single",0)))
        self.assertTrue(all(c.prompts(k)["line"]==c.INVITE for k in c.PANEL))

    def test_crop(self):
        text="Lena saw Pat.\n"+"red "*150+"Last."
        self.assertTrue(excerpt(text,"own",0).startswith("Lena saw Pat. "))
        self.assertTrue(excerpt(text,"last",0).endswith("Last."))
        self.assertFalse(excerpt(text,"blank",0))

    def test_answer(self):
        q=dict(job="drummer",item="glass")
        raw=dict(text="Lena saw a glass.",reason="end",ids=[],blocked=0)
        prior=c.norm("Lena saw a glass. She picked it up.")
        self.assertEqual(c.score(q,"line",raw,"Lena","Jill",prior),(1,0,1))
        self.assertEqual(c.score(q,"line",raw,"Jill","Lena",prior),(0,1,1))
        self.assertEqual(c.score(q,"line",dict(raw,reason="limit"),"Lena","Jill",prior),(0,0,1))
        self.assertEqual(c.score(q,"line",dict(raw,text="Lena broke a glass."),"Lena","Jill",prior),(1,0,0))
        self.assertEqual(c.score(q,"name",dict(raw,text="Lena"),"Lena","Jill",prior),(1,0,0))

    def test_pair(self):
        y=dict(correct=1,repair=0,harm=0,alternate=0,repeated=0,inspected=0,
               strict=0,new_strict=0,came_back=0,utility10=10)
        x=dict(y,repair=1,inspected=1,strict=1,new_strict=1,utility10=9)
        def row(z,d):
            return dict(panel="single",j=4,draw=d,valid=1,extended=1,transfer=1,
                        target="line",distinct=1,direct=d,values={k:z for k in c.MODES})
        a,b=row(x,0),row(y,1)
        out=lambda:c.summary([a,b])[1][0]
        self.assertEqual(out()["long"],1)
        b["distinct"]=0
        a["distinct"]=0
        self.assertEqual(out()["repaired"],0)


if __name__=="__main__":
    unittest.main()
