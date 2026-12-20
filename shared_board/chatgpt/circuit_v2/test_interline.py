import unittest
from interline_cases import panel,lock,STUDY
import quarters_cases as first
import weftr_exam as second


class Worlds(unittest.TestCase):
    def test_identical_panels(self):
        self.assertEqual(list(panel("main")),list(first.held()))
        self.assertEqual(list(panel("novel")),list(second.held()))
        self.assertEqual(len(lock()),64)

    def test_question_only(self):
        for x,y in zip(panel("main"),panel("question"),strict=True):
            self.assertNotEqual(x["ask"],y["ask"])
            self.assertEqual(x,dict(y,ask=x["ask"]))

    def test_update_only(self):
        for x,y in zip(panel("main"),panel("revision"),strict=True):
            a,b=x["before"],y["before"]
            self.assertEqual(x,dict(y,before=a))
            j=1 if x["delay"]>=2 else 2
            self.assertEqual([a[i]!=b[i] for i in range(3)],[i==j for i in range(3)])

    def test_four_answers(self):
        for k in STUDY:
            rows=list(panel(k))
            for j in range(0,len(rows),4):
                x,y,z,t=rows[j:j+4]
                self.assertEqual(x["truth"],x["alternative"])
                self.assertEqual(y["truth"],z["truth"])
                self.assertEqual(y["truth"],x["old"])
                self.assertEqual(x["before"],t["before"])
                self.assertNotEqual(x["read"],t["read"])


if __name__=="__main__":
    unittest.main()
