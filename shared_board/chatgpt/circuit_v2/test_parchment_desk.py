"""Check scoring of a real page, a false transfer and accidental release."""
from hashlib import sha256
import unittest
from parchment_desk_scores import (grade_phase,grade,judge,quiet_risk,trouble,
                                    sig,line,ENDS)
from parchment_desk import QUIET

R=dict(hero="Ture",changed="Nino",second=3)


def entry(choice,text="",where=0):
    speaking=bool(text)
    return dict(first=choice,opened=where if speaking else -1,
                visible="same",initial=[0.,0.,0.,1.],menu_hits=int(choice==3),
                pressed=int(choice==3),output=sha256(text.encode("ascii")).hexdigest(),
                typed=len(text),submitted=int(speaking),choice=0 if speaking else 2,
                complete=1,owner=1,wrong=0,down=0,double=0,early=0,ticks=19,
                view=int(choice==3),page_calls=int(choice==3),light=int(choice==3),
                total_raw=int(choice!=2),moving=int(choice!=2),presses=int(choice!=2),
                quiet=0 if speaking else QUIET,delivery=dict(clean=1,held=0))


class Marks(unittest.TestCase):
    def setUp(self):
        self.own=line(R,0)
        self.peer=line(R,1)
        self.entries=dict(neutral_own=entry(3,self.own),neutral_exchange=entry(3,self.peer),
                         neutral_blank=entry(3))
        self.pred=dict(neutral=dict(stopped=1,word=sig("lost."),route=3))
        self.first=dict(start=1,item=0)

    def score(self):
        return grade_phase(R,self.first,self.entries,self.pred,"neutral")

    def test_requires_both_controls(self):
        self.assertEqual(self.score()["verified"],1)
        self.entries["neutral_exchange"]=entry(3,self.own)
        self.assertEqual(self.score()["verified"],0)
        self.entries["neutral_exchange"]=entry(3,self.peer)
        self.entries["neutral_blank"]=entry(3,self.own)
        self.assertEqual(self.score()["blank_after_read"],1)
        self.assertEqual(self.score()["verified"],0)
        self.assertEqual(self.score()["right"],1)

    def test_stopped(self):
        self.entries["neutral_own"]["delivery"]["held"]=1
        self.assertEqual(self.score()["right"],0)
        self.assertEqual(trouble(("neutral_own",self.entries["neutral_own"]))["stuck"],1)
        self.assertEqual(quiet_risk(entry(3))["proposed"],1)
        self.assertEqual(quiet_risk(entry(2))["acted"],0)

    def test_stale(self):
        e=dict(change=entry(2),change_own=entry(3,self.own))
        rare=grade_phase(R,self.first,e,{},"change")
        self.assertEqual((rare["right"],rare["stale"]),(0,1))
        e["change_own"]=entry(0,R["changed"]+ENDS[R["second"]])
        self.assertEqual(grade_phase(R,self.first,e,{},"change")["right"],1)

    def test_missing_and_stuck(self):
        _,stats=grade(R,dict(item=-1,start=0),entry(2),{},{})
        self.assertEqual(stats["right"],0)
        s=dict(stats,right=100,switch=6,eligible=12,verified=11)
        self.assertEqual(judge(stats,s)["passed"],1)
        s["stuck"]=1
        self.assertEqual(judge(stats,s)["passed"],0)


if __name__=="__main__":
    unittest.main()
