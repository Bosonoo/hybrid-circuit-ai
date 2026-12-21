"""Independent fixtures. The model must read both pages and release its word."""
import unittest
from inset_measure import grade_sentence,next_lines
from inset_cases import scenes


def answer(text,limit=False):
    return dict(text=text,reason="limit" if limit else "end",blocked=0)


class Grades(unittest.TestCase):
    def test_sentence(self):
        q=next(scenes())
        text=q["name"]+" used the "+q["obj"]+"."
        self.assertEqual(grade_sentence(answer(text),q,False)["full"],1)
        self.assertFalse(grade_sentence(answer(text,True),q,False)["full"])
        self.assertFalse(grade_sentence(answer(text),q,True)["full"])
        self.assertFalse(grade_sentence(answer(q["name"]+"."),q,False)["full"])
        self.assertFalse(grade_sentence(answer(text+" A second."),q,False)["full"])
        other=q["name"]+" gave "+q["twin"]+" the "+q["obj"]+"."
        self.assertFalse(grade_sentence(answer(other),q,False)["full"])

    def test_paired(self):
        refs=[dict(source="own",history="sham",both_written=int(q["index"]>=2)) for q in scenes()]
        records={}
        for k in ("real","swapped"):
            for v in ("own","other","blank"):
                target="twin" if v=="other" and k=="real" else "name"
                records[k+"_"+v]=[answer(q[target]+" used the "+q["obj"]+".") for q in scenes()]
        a,b=next_lines(records,refs)["more"]
        self.assertEqual((a["full"],b["full"]),(5,0))
        self.assertEqual(a["blank"],0)
        self.assertTrue(a["passed"])
        self.assertFalse(b["passed"])
