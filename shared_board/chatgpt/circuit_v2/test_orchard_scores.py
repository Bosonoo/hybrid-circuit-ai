"""ORCHARD scorer checks. No networks, imported examples or results needed."""
import unittest
import orchard_scores as s
from orchard_match import positions
from orchard_cases import extra
from spindle_cases import REPLIES


def panel(a=0,b=0,c=0,n=100):
    y={}
    for name,k in zip(("orchard","refrain","spindle"),(a,b,c)):
        y[name]={"trial":positions([k]+[0]*(n-1) if n else [])}
    return y


class ReuseTests(unittest.TestCase):
    def test_side(self):
        r=dict(nwords=100,mode="xlong",index=2,through=1)
        a=s.examine(r,panel(0,0,50),"trial","orchard")
        b=s.examine(r,panel(0,0,50),"trial","spindle")
        self.assertEqual((a["strict"],b["strict"]),(1,0))
        self.assertEqual((a["all8"],a["third8"]),(50,50))
        self.assertEqual(a["all8"],b["all8"])
        self.assertEqual(s.examine(r,panel(0,16,0),"trial","orchard")["strict"],0)
        self.assertEqual(s.examine(r,panel(15,15,0),"trial","orchard")["strict"],1)
        r.update(nwords=0)
        self.assertFalse(s.examine(r,panel(n=0),"trial","orchard")["strict"])

    def test_transfer(self):
        def answer(t):
            return dict(text=t,reason="end",ids=[],blocked=0)
        answers=[]
        for case in extra():
            seq=[case["obj"],case["job"],"ok",case["alt"],case["name"],"ok",case["obj"],case["name"]]
            answers.append(dict(draft=answer(""),**dict(zip(REPLIES,map(answer,seq)))))
        rows=s.assess("xlong",answers)
        self.assertEqual(len(rows),12)
        self.assertTrue(all(x["all_answers"] and not x["through"] for x in rows))
        answers[3]["sham_prop"]=answers[3]["change_prop"]
        self.assertEqual(sum(x["all_answers"] for x in s.assess("xshort",answers)),11)


if __name__=="__main__":
    unittest.main()
