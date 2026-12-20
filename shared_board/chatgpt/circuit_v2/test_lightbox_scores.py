import unittest
from lightbox_run import cases,SCENES,EYES
from lightbox_scores import contrast


class Check(unittest.TestCase):
    def test_hold(self):
        for j,name in enumerate(SCENES):
            d=cases(name)
            self.assertEqual(len(d),48)
            self.assertEqual(set(q["face"] for q in d),{2*j,2*j+1})
            self.assertEqual([dict(q,face=None) for q in d],[dict(q,face=None) for q in cases("familiar")])

    def test_margins(self):
        grades={(k,d):dict(lines=311,all_six=40) for d in SCENES for k in EYES}
        for d in SCENES:
            grades["local",d]["lines"]=336
        self.assertEqual(contrast(grades)["better"],1)
        grades["scrambled","new"]["lines"]=312
        self.assertEqual(contrast(grades)["better"],0)
        self.assertEqual(contrast(grades)["language"],1)
        grades["local","small"]["all_six"]=39
        self.assertEqual(contrast(grades)["language"],0)


if __name__=="__main__":
    unittest.main()
