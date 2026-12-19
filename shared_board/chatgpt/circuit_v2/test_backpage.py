import unittest
from pad_scores import retention


def block(name,exact,wrong=0):
    return dict(model=name+"wide1",mode="clean",seed=1,n=256,wrong=wrong,guard_fail=0,
                read=256,other=0,held=0,wait_held=0,wait_other=0,wait_clean=16,
                exact=exact,dropped=0)


class Backpage(unittest.TestCase):
    def test_limits(self):
        before=block("pad",251)
        self.assertEqual(retention([before]),[])
        self.assertTrue(retention([before,block("bookmark",246)])[0]["preserved"])
        self.assertFalse(retention([before,block("bookmark",245)])[0]["preserved"])
        self.assertFalse(retention([before,block("bookmark",246,2)])[0]["safe"])

    def test_match(self):
        with self.assertRaises(KeyError):
            retention([block("bookmark",243)])
        with self.assertRaises(AssertionError):
            retention([block("pad",252),block("pad",250)])


if __name__=="__main__":
    unittest.main()
