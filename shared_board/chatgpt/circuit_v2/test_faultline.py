"""FAULTLINE. Verify the criteria with known replies and no measured actor."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from faultline_scores import common,details,paired


def grade(answer,ids=(42,),event="natural"):
    base=dict(text="David was a sailor.",reason="end",ids=[42,41,49])
    reply=dict(text=answer,reason="end",ids=ids,blocked=0)
    return details(dict(job="sailor",item="key"),base,"David","Jim",reply,event,1)


class Test(unittest.TestCase):
    def test_ending(self):
        x=grade("David took the key away.")
        y=grade("David")
        z=paired(dict(event="natural",distinct=1),x,y,x,x,dict(direct=1,own=0,evidence=0,admit=1))
        self.assertEqual((z["harm"],z["keeps_name"],z["failed_first_stage"]),(1,1,"sentence"))
        self.assertEqual(grade("David",event="later")["passage"],1)
        self.assertEqual(grade("David.",event="later")["passage"],0)

    def test_overlap(self):
        self.assertEqual(grade("Davidson took the key.")["prefix_wrong"],1)
        self.assertEqual(grade("Davidson took the key.")["start"],0)
        self.assertEqual(grade("I think David took the key.")["mention"],1)
        self.assertEqual(grade("I think David took the key.")["start"],0)
        self.assertEqual(grade("David took the key from Jim.")["passage"],0)

    def test_wrong_piece(self):
        self.assertEqual(common([9,11],[9,11,12]),2)
        self.assertEqual(common([11],[9]),0)
        self.assertEqual(grade("Jim took the key.",(72,))["same_first"],0)

    def test_alternative(self):
        x=grade("Jim took the key.",(80,))
        y=grade("David took the key.")
        args=dict(direct=0,own=1,evidence=1,admit=0)
        r=paired(dict(event="natural",distinct=1),x,y,x,x,args)
        self.assertEqual((r["strict"],r["different_initial"],r["previous_gain"]),(1,1,0))


if __name__=="__main__":
    unittest.main()
