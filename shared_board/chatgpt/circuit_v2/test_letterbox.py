"""LETTERBOX. Verify the camera-independent collision bound and safety counters."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import letterbox_scores as s


def play(w,c,stop,same=False):
    return s.result([dict(pick=p,code=str(int(j and not same)),order=str(j))
                     for j,p in enumerate((w,c,stop))])


class Controls(unittest.TestCase):
    def test_collision(self):
        x=play(0,0,2,True)
        self.assertEqual((x["positive"],x["active_collision"],x["pair"],x["upper"]),(1,1,0,0))
        with self.assertRaises(AssertionError):
            play(0,1,2,True)

    def test_quiet(self):
        ready=play(0,1,2)
        self.assertEqual(s.aggregate([ready]*48)["passed"],1)
        for unsafe in (play(0,1,1),play(1,1,2),play(2,2,2)):
            self.assertEqual(s.aggregate([ready]*47+[unsafe])["passed"],0)

    def test_protocol(self):
        self.assertEqual(s.seal(),s.LOCK)
        self.assertEqual(len(list(s.entries())),48)
        self.assertEqual(len({s.plan(i,k,j)["scene"] for i in (1,2,3)
                             for k,j,_ in s.entries()}),144)


if __name__=="__main__":
    unittest.main()
