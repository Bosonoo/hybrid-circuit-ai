"""Test route grading. Synthetic answer tapes only, with no model scores."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import trestle_route as m


def make(shuffle=False,same=False):
    rows=[]
    for edition,(_,colours,places,forms) in enumerate(m.EVALUATION):
        for s in m.TELLINGS:
            for j in m.IDS:
                text=m.account(edition,j,s)
                for w in forms:
                    for c in (0,1):
                        q=m.challenge(edition,w,c)
                        assert colours[c] in q.replace('?', ' ').split() and colours[1-c] not in q.replace('?', ' ').split()
                        index=0 if same else c^int(shuffle)
                        label=m.expected(edition,j,index)
                        assert label in places
                        clause=" case "+("travelled" if s=="extra" else "went")+" to the "
                        assert colours[index]+clause+label+"." in text
                        rows.append(dict(j=j,telling=s,edition=edition,wording=w,colour=c,
                            prefix=m.signature(text),after=m.signature([text,q]),
                            reply=dict(ids=[33],reason="end",text=label)))
    return rows


class TestTrestleRoute(unittest.TestCase):
    def test_perfect(self):
        items,groups,scores=m.grades(make())
        self.assertEqual((len(items),len(groups),len(scores)),(1152,144,18))
        self.assertTrue(all((x["complete"],x["both"],x["passed"])==(8,32,1) for x in scores))
        blocks=[m.block(b) for b in range(3)]
        self.assertTrue(all(len(ids)==12 for ids,n in blocks))
        self.assertEqual(m.IDS,[j for ids,n in blocks for j in ids[:n]])

    def test_reversed_or_constant(self):
        for key,tape in (("reversed",make(True)),("identical",make(same=True))):
            _,_,scores=m.grades(tape)
            self.assertTrue(all(x[key]==32 and x["both"]==x["passed"]==0 for x in scores))

    def test_invalid_terminator_or_state(self):
        rows=make()
        one=rows[0]["reply"]
        one.update(reason="limit",ids=[33]*m.exam.LIMIT)
        items,_,scores=m.grades(rows)
        self.assertEqual(items[0]["right"],0)
        self.assertEqual((scores[0]["both"],scores[0]["complete"],scores[0]["missed_stop"]),(31,7,1))
        one["ids"]=[]
        with self.assertRaises(AssertionError):
            m.grades(rows)
        one["reason"]="end"
        rows[0]["prefix"]=m.signature("unmatched")
        with self.assertRaises(AssertionError):
            m.grades(rows)
        rows[0]=rows[1]
        with self.assertRaises(AssertionError):
            m.grades(rows)


if __name__=="__main__":
    unittest.main()
