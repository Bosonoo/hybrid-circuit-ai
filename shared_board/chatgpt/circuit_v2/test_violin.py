"""VIOLIN. Independently execute events parsed from the two controlled descriptions."""
import re
from collections import Counter
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import violin_cases as task


def simulate(text):
    colours=re.findall(r"\b(red|blue) case",text)
    mentions=colours[:2]
    assert len(mentions)==2 and set(mentions)=={"red","blue"}
    order=mentions[::-1] if " after " in text else mentions
    box=None
    for c in order:
        box=c
    witness=box
    if " took the violin out " in text or " unpacked the violin " in text:
        box=None
    if "kept watching" in text or "saw the next step" in text:
        witness=box
    places={None:"studio"}
    for c,t in re.findall(r"(red|blue) case (?:went|travelled) to the (\w+)",text):
        assert c not in places
        places[c]=t
    assert len(places)==3
    return (mentions[0],*order,box or "none",places[box],places[witness],places["red"],places[order[0]])


class Cases(unittest.TestCase):
    def test_world(self):
        self.assertEqual(len(task.lock()),64)
        for v in task.TELLINGS:
            for j in range(64):
                self.assertEqual(task.gold(j),simulate(task.tell(j,v)))
                self.assertEqual(task.gold(j),task.gold(j^8))
                self.assertEqual((task.gold(j)[4]!=task.gold(j)[5]),j&48==16)
    def test_bow(self):
        for v in task.TELLINGS:
            for j in range(0,64,4):
                self.assertEqual(Counter(task.tell(j,v).split()),Counter(task.tell(j^3,v).split()))
                self.assertNotEqual(task.gold(j)[1],task.gold(j^3)[1])
                self.assertNotEqual(task.gold(j)[7],task.gold(j^3)[7])
    def test_scoring(self):
        def see(x,s="end"):
            return task.grade(dict(text=x,reason=s,ids=[],blocked=0),"red",0)
        self.assertTrue(see(" Red. ")["correct"])
        self.assertFalse(see("red","limit")["correct"])
        self.assertFalse(see("the red case")["correct"])
        self.assertFalse(see("Red.")["literal"])
        self.assertFalse(see("red?")["correct"])
        self.assertEqual(see("blue")["domain"],1)
    def test_timing(self):
        for j in range(64):
            self.assertEqual(task.gold(j)[0],task.gold(j^2)[0])
            self.assertNotEqual(task.gold(j)[1],task.gold(j^2)[1])
            self.assertEqual(task.gold(j)[1:],task.gold(j^1)[1:])


if __name__=="__main__":
    unittest.main()
