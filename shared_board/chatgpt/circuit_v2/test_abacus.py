from collections import Counter
import unittest
from abacus_cases import cases,grade,summaries,N,TEXT,TESTS
from abacus_run import describe,conditions


class NumberChecks(unittest.TestCase):
    def test_complete_table_and_negatives(self):
        items=list(cases())
        self.assertEqual(len(items),1440)
        self.assertEqual(len(set(q["prompt"] for q in items)),1426)
        self.assertEqual(len(list(conditions())),24)
        self.assertTrue(all(v==N for v in Counter(q["task"] for q in items).values()))
        self.assertEqual(set((q["left"],q["right"]) for q in items if q["task"]=="regular"),
                        {(i,j) for i in range(1,13) for j in range(1,11)})
        for k in range(N):
            p={q["task"]:q for q in items if q["block"]==k}
            for a,b in (("regular","fresh"),("fresh","reverse"),("edge","back")):
                self.assertEqual(p[a]["answer"],p[b]["answer"])
            for a,b in (("plus","less"),("first","second"),("copy","fresh")):
                self.assertNotEqual(p[a]["answer"],p[b]["answer"])
            self.assertEqual(p["plus"]["prompt"].replace("gains","loses"),p["less"]["prompt"])
            self.assertEqual(p["first"]["prompt"].split("?")[0].split(" Total")[0],
                             p["second"]["prompt"].split("?")[0].split(" Total")[0])
            self.assertGreater(int(p["far"]["answer"]),60)

    def test_grade_and_overaddition(self):
        q=next(r for r in cases() if r["task"]=="less")
        s=str(q["left"]+q["right"])
        self.assertEqual(grade(q,s,"end")["addition_error"],1)
        self.assertEqual(grade(q,q["answer"]+".","limit")["passed"],0)
        self.assertEqual(grade(q,"  "+q["answer"]+"! ","end")["passed"],1)
        self.assertEqual(grade(q,"Probably "+q["answer"],"end")["passed"],0)

    def test_pairs_and_partial(self):
        rows=[describe(q,dict(ids=[30],reason="end",blocked=0,text=q["answer"])) for q in cases()]
        trials,pairs,summary=summaries(rows)
        self.assertEqual(len(trials),len(TEXT))
        self.assertTrue(summary["full"])
        self.assertTrue(all(x["joint"]==N for x in pairs))
        with self.assertRaises(AssertionError):
            summaries(rows[:-1])
        for r in rows:
            if r["task"]=="less" and r["block"]<20:
                r["passed"]=0
        trials,pairs,summary=summaries(rows)
        self.assertFalse(summary["full"])
        self.assertTrue(summary["narrow"])
        self.assertEqual(next(p["joint"] for p in pairs if p["name"]=="operation"),100)


if __name__=="__main__":
    unittest.main()
