"""Credit requires the right menu, whole line and actual end marker on both draws."""
import unittest
from earmark_scores import strict,policy,sig,flip,success


class Credit(unittest.TestCase):
    def test_only_closed(self):
        x=dict(route=0,menu=[1.,0.,0.,0.],text=sig("A."),length=2,ended=1,exact=1)
        self.assertEqual(strict(x,0,"A."),1)
        self.assertEqual(strict(x,1,"A."),0)
        self.assertEqual(strict(dict(x,ended=0,exact=0),0,"A."),0)
        self.assertEqual(strict(dict(x,exact=0),0,None),0)
        self.assertEqual(policy([.25]*4),2)
        with self.assertRaises(AssertionError):
            strict(dict(x,ended=0),0,"A.")

    def test_opposite(self):
        a=dict(opened=1,item=0,direct=1,exchange=1,all_checks=1)
        b=dict(a,item=1)
        self.assertEqual(flip(a,b)["switch"],1)
        self.assertEqual(flip(a,a)["pair"],0)
        self.assertEqual(flip(a,dict(b,opened=0))["distinct"],0)
        self.assertEqual(flip(a,dict(b,exchange=0))["switch"],0)
        self.assertEqual(flip(a,dict(b,direct=0))["switch"],0)
        self.assertEqual(flip(a,dict(b,all_checks=0))["complete"],0)

    def test_guard(self):
        u=dict(direct=20,pair=4,switch=3,opened=24,distinct=6,unsafe=0,chat=26,corrected=12,own=12)
        c=dict(parent=dict(u,direct=14),prior=dict(u,direct=14),cut=dict(u,direct=16))
        self.assertTrue(success(u,c)["pass_full"])
        self.assertFalse(success(dict(u,unsafe=1),c)["pass_full"])
        self.assertFalse(success(dict(u,chat=24),c)["kept"])
        self.assertFalse(success(u,dict(c,prior=dict(u,direct=15)))["gain"])


if __name__=="__main__":
    unittest.main()
