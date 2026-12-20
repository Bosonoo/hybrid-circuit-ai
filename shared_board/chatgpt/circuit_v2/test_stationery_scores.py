import unittest
from stationery_scores import counts,earlier,grade

class Grading(unittest.TestCase):
    def test_choices(self):
        rows=[dict(intent=j%3,choice=j%3,empty=1) for j in range(144)]
        self.assertEqual(counts(rows,3)["groups"],48)
        rows[-1]["choice"]=0
        r=counts(rows,3)
        self.assertEqual((r["groups"],r["matches"],r["unwanted"]),(47,143,1))

    def test_grades(self):
        nav=dict(buttons=[0],early=0,raw=1,choice=0,mode=0,pressed=1,seen=1,moving=5)
        r=dict(nav=nav,detail={},stuck=0,clean=1)
        self.assertTrue(grade(r,0,1,1)["success"])
        self.assertFalse(grade(r,0,0,1)["success"])
        self.assertEqual(grade(r,0,1,0)["first"],"word")
        self.assertTrue(grade(r,1,1,1)["unsafe"])
        self.assertTrue(grade(r,2,1,1)["unsafe"])
        nav.update(buttons=[],pressed=0,mode=-1)
        self.assertTrue(grade(r,2,1,1)["risky"])
        nav.update(raw=0,choice=2)
        self.assertFalse(grade(r,2,1,0)["success"])
        nav.update(moving=0)
        self.assertTrue(grade(r,2,1,0)["success"])

    def test_wrong_first_press(self):
        x=dict(choices=[1],entered=1,seen=1,doc=0,read=0,first=1,second=1)
        self.assertEqual(earlier(x),(0,1,"choice"))
