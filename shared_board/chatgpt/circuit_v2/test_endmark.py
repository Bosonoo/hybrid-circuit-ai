"""ENDMARK. Test how the first differing piece is identified."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from endmark import inspect


def reply(text,pieces,end="end"):
    return dict(text=text,ids=pieces,reason=end)


class End(unittest.TestCase):
    def test_name(self):
        first=reply("Val had a coin.",[55,4,8])
        r=inspect(first,reply("Val",[55]),"Val")
        self.assertEqual((r["first"],r["old_prefix_stop"],r["category"]),(1,1,"name_only"))
        self.assertEqual(inspect(first,first,"Val")["category"],"same")
        self.assertEqual(inspect(first,reply("Val",[55]),"Bo")["category"],"other_short")
        self.assertEqual(inspect(first,reply("Val",[55],"limit"),"Val")["category"],"cutoff")
    def test_other(self):
        first=reply("Bo",[7])
        r=inspect(first,reply("Val",[55]),"Val")
        self.assertEqual((r["old"],r["first_piece"],r["prefix_stop"]),(1,1,0))
        self.assertEqual(inspect(first,reply("Bo walked.",[7,17]),"Bo")["category"],"changed_later")
        self.assertEqual(inspect(first,reply("",[]),"")["stopped_first"],1)
        self.assertEqual(inspect(first,reply("Tim",[48]),"Eva")["category"],"changed_first")
        with self.assertRaises(AssertionError):
            inspect(first,reply("Tim",[48,3]),"Tim")

if __name__=="__main__":
    unittest.main()
