import unittest
import everyquestion_scores as e


class AllQuestions(unittest.TestCase):
    def row(self,d,o,c,eligible=1):
        return e.value(dict(direct=d,offered=o,eligible=eligible),c)

    def test_earns_benefit(self):
        good=e.per_image([self.row(1,1,1),self.row(0,1,3)])
        self.assertEqual((good["projected"],good["u8"],good["fixed8"]),(2,15,14))
        simple=e.per_image([self.row(1,1,3),self.row(0,1,3)])
        self.assertEqual((simple["upper"],simple["u8"],simple["look_known"]),(2,14,1))
        self.assertEqual(e.margin(good,simple,simple)["clear"],0)

    def test_wrong_direction_subtracts(self):
        r=e.per_image([self.row(1,0,3),self.row(0,1,1)])
        self.assertEqual([r[k] for k in ("need","known","lost","lost_by_look","projected","u8")],
                         [1,1,1,1,0,-1])
        a=e.per_image([self.row(1,0,1),self.row(0,1,3)])
        self.assertEqual(e.margin(a,r,r)["clear"],1)

    def test_no_room_at_the_output(self):
        signal=dict(before1=.25,before3=.20,actual1=.40,actual3=.05)
        self.assertFalse(e.available(signal))
        self.assertTrue(e.available(dict(signal,before1=.45,actual1=.60)))
        with self.assertRaises(AssertionError):
            e.available(dict(signal,actual1=.1))
        r=e.value(dict(eligible=1,direct=0,offered=1),2,False)
        self.assertEqual((r["blocked_wait"],r["blocked_need"],r["response_ceiling"]),(1,1,0))

    def test_no_menu_and_bad_start(self):
        r=e.per_image([self.row(1,1,2),self.row(1,0,0),self.row(1,1,-1,0),
                       self.row(1,1,3,0),self.row(0,0,3)])
        self.assertEqual([r[k] for k in ("n","eligible","lost","repair","look_ineligible",
                         "look_neither","absent","projected")],[5,3,2,0,1,1,1,0])
        with self.assertRaises(AssertionError):
            self.row(1,0,-1)

    def test_pair_tamper(self):
        x=dict(a="0",b="1",swap_a=3,swap_b=1,both=1,delivered=1,strong=0,reverse=1)
        sample={"0":dict(image="a",kept=1),"1":dict(image="a",help=1,strict=0)}
        selected={"0":1,"1":3}
        self.assertEqual(e.checkpairs([x],sample,selected)["reverse"],1)
        with self.assertRaises(AssertionError):
            e.checkpairs([x,x],sample,selected)
        with self.assertRaises(AssertionError):
            e.checkpairs([dict(x,strong=1)],sample,selected)
        with self.assertRaises(AssertionError):
            e.checkpairs([x],{**sample,"1":dict(sample["1"],image="b")},selected)

    def test_conditional_ceiling(self):
        a=e.per_image([self.row(1,0,1)])
        b=e.per_image([self.row(0,1,3)])
        total=e.aggregate([a,b])
        self.assertEqual(total["fixed"],2)
        self.assertEqual(max(total["known"],total["offered"]),1)
        with self.assertRaises(AssertionError):
            e.index([{"j":"1"},{"j":"1"}],"j")


if __name__=="__main__":
    unittest.main()
