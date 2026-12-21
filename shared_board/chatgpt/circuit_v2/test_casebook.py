"""Check oracle scope, per-world and per-history accounting in CASEBOOK."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import casebook_scores as m


def record(fixed=True):
    def word(text):
        return dict(text=text,reason="end")
    data=dict(actions={},inputs={})
    rows=dict(answers=[])
    for draw in m.g.DRAWS:
        opening=m.g.COLOURS[draw]
        data["inputs"][str(draw)]=dict(opening=[word(opening)]*12)
        for s,r in m.g.HISTORIES:
            for t in (0,1):
                for q in range(3):
                    item=f"{draw}{s}{r}{t}{q}"
                    direct,own=int(q!=0),int(q==0)
                    if not fixed and (q,s,r,t)==(2,1,1,1):
                        direct=0
                    words=dict(chosen=opening,own=opening,empty="place",direct="place",twin="other")
                    data["actions"][item]=dict(answers={k:[word(v)]*12 for k,v in words.items()})
                    rows["answers"].extend(dict(d=draw,j=j,switch=s,route=r,t=t,q=q,chosen=own,look=1,
                        direct=direct,own=own,ack=1,repair=own,spoil=direct,valid=1,different=1) for j in range(12))
    return data,rows


class Test(unittest.TestCase):
    def test_ceiling(self):
        _,stats=m.measure(*record())
        self.assertEqual([x["exact"] for x in stats],[192,384,192,576,576])
        self.assertEqual([x["complete"] for x in stats],[0,0,0,24,24])
        self.assertEqual(stats[-1]["complete_twins"],12)
        self.assertEqual(stats[-1]["both_correct"],288)

    def test_failure_binds(self):
        _,stats=m.measure(*record(False))
        self.assertEqual(stats[-1]["exact"],552)
        self.assertEqual(stats[-1]["complete"],0)
        self.assertEqual(stats[-1]["visits"],72)

    def test_acknowledgement(self):
        doc,rows=record()
        for row in rows["answers"]:
            if (row["j"],row["d"])==(0,0):
                row["ack"]=0
        _,stats=m.measure(doc,rows)
        self.assertEqual(stats[-1]["raw_starts"],24)
        self.assertEqual(stats[-1]["complete"],23)
        self.assertEqual(stats[-1]["complete_twins"],11)

    def test_bad_selector(self):
        doc,rows=record()
        rows["answers"][0]["look"]=0
        with self.assertRaises(AssertionError):
            m.measure(doc,rows)


if __name__=="__main__":
    unittest.main()
