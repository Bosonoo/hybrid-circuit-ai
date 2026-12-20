"""Course generation, cold restarts, no crossing the new boundary."""
from itertools import islice
import unittest

import weft_cases
import weftr_cases as mix
import weftr_exam
import weft_train
import weftr_train


class Grammar(unittest.TestCase):
    def test_same_math(self):
        for k in ("lesson","train_batch","check","objective","write_sequence","exact","Binder"):
            self.assertIs(getattr(weftr_train,k),getattr(weft_train,k))

    def test_saved_split(self):
        self.assertEqual(weftr_exam.audit(),"487a4a09cd1d26babc778c928b44aa101ad33d8a73d388907945407e59236ae7")
        old={x["ask"] for x in mix.q.held()}
        rows=list(weftr_exam.held())
        self.assertFalse(old&{x["ask"] for x in rows})
        for i in range(0,192,4):
            a,b,c,d=rows[i:i+4]
            self.assertEqual(a["before"],d["before"])
            self.assertEqual(b["truth"],c["truth"])
            self.assertNotEqual(a["read"],d["read"])
            self.assertNotEqual(a["truth"],b["truth"])

    def test_only_words(self):
        for i in (1,2,3):
            blocked=mix.reserve()
            p=list(islice(mix.course(i),144))
            self.assertEqual(p,list(islice(mix.course(i),144)))
            for (a,u),(b,v) in zip(p,weft_cases.course(i)):
                self.assertEqual(u,v)
                self.assertEqual({k:z for k,z in a.items() if k not in ("before","ask")},
                                 {k:z for k,z in b.items() if k not in ("before","ask")})
                if not a["truth"]:
                    self.assertEqual(a,b)
                    continue
                self.assertFalse(set((*a["before"],a["ask"]))&blocked)
                j=1+int(a["delay"]>=2)
                self.assertEqual(a["before"][j],b["before"][j])
                self.assertIn(a["truth"]," ".join(a["before"]))


if __name__=="__main__":
    unittest.main()
