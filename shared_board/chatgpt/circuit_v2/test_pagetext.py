import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pagetext_scores import study
from scrap_cases import cases


class PageText(unittest.TestCase):
    def test_pair(self):
        rows=list(cases())
        def frame(row):
            text="{name} made a {colour} {item} for a friend. A friend found it and gave it back to {name}.".format(**row)
            a,b,key=study(text,row)
            self.assertTrue(a and b)
            return key
        self.assertEqual(frame(rows[0]),frame(rows[1]))

    def test_mismatch(self):
        card=next(cases())
        s="{name} made a {colour} {item} for a friend. No one answered.".format(**card)
        self.assertEqual(study(s,card)[:2],(True,False))
        self.assertEqual(study("",card)[:2],(False,False))


if __name__=="__main__":
    unittest.main()
