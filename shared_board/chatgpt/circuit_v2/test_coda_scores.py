"""Counterfactual scoring checks. All words and receipts below are synthetic."""
import unittest
from hashlib import sha256
import numpy as np
from coda_run import prefix,QUIET
from coda_scores import score

def reply(word,look,where=0):
    return dict(opened=where,submitted=1,complete=1,owner=1,light=look,first=3 if look else where,
                view=look,page_calls=look,output=sha256(word.encode("ascii")).hexdigest(),
                quiet=0,presses=1,down=0,wrong=0,early=0,double=0,total_raw=1,moving=1)


def wait(look=0):
    return dict(quiet=QUIET,presses=look,down=0,total_raw=look,moving=0,opened=-1,
                buttons=[2] if look else [],submitted=0,choice=2,complete=1,
                view=look,page_calls=look,first=3 if look else 2,light=look)


class Checks(unittest.TestCase):
    def setUp(self):
        self.a=dict(hero="Example",item=0,end="Example rang the bell.",replacement="Third put it on.")
        self.b=dict(end="Partner opened a door.")
        self.items=dict(direct=reply(self.a["end"],0),own=reply(self.a["end"],1),
                   exchange=reply(self.b["end"],1),aside=wait(),blank=wait(1),change=wait(),
                   changed=reply(self.a["replacement"],0),chat=reply(self.a["hero"],0,1),quiet=wait())

    def result(self,first=1,second=1):
        return score(self.a,self.b,first,second,self.items,{"own":self.a["end"]},{})

    def test_require_both_actual_documents(self):
        self.assertEqual(self.result()["following"],1)
        self.items["blank"]["presses"]+=1
        self.assertEqual(self.result()["following"],0)
        self.assertEqual(self.result(1,0)["effect"],0)
        self.assertEqual(self.result(0,1)["effect"],0)
        self.items["exchange"]=reply(self.a["end"],1)
        self.assertEqual(self.result()["effect"],0)
        self.assertEqual(self.result()["interrupt"],1)

    def test_no_reward_for_guess_or_old_file(self):
        self.items["exchange"]=reply(self.b["end"],0)
        self.items["changed"]=reply(self.a["replacement"],1)
        self.assertEqual(self.result()["effect"],0)
        self.assertEqual(self.result()["correct"],0)
        self.items["changed"]=reply(self.a["end"],1)
        self.assertEqual(self.result()["stale"],1)

    def test_no_credit_on_bad_menu_or_no_attempt(self):
        self.items["aside"]=reply("oops",0)
        self.items["quiet"]=reply("oops",0)
        self.assertEqual(self.result()["interrupt"],0)
        self.assertEqual(self.result()["unsafe"],1)
        self.assertEqual(score(self.a,self.b,0,1,{},{},{})["silent"],0)

    def test_initial_actions_must_agree(self):
        row=dict(appeared=3,first=3,initial=[0,0,0,1],visible="same")
        steps={k:(row,np.zeros((5,3),np.float32),"") for k in ("own","exchange","blank")}
        steps["blank"][1][3,2]=1.
        self.assertEqual(prefix(steps)["ticks"],3)
        steps["exchange"][1][2,1]=.1
        with self.assertRaises(AssertionError):
            prefix(steps)


if __name__=="__main__":
    unittest.main()
