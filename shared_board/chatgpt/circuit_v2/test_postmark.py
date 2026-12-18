"""No simulator rollouts required to check the new controls."""
import unittest
from collections import namedtuple
import torch
import postmark as pm
import postmark_test as exam
import thread_memory as t
import trail_memory as z


def synthetic(rows,trail=True):
    State=namedtuple("State",("live","body"))
    Live=namedtuple("Live",("charges","held"))
    Cell=namedtuple("Cell",("lkey","links"))
    Body=namedtuple("Body",("keys",))
    width=z.CUT+z.FEATURES if trail else t.PREVIOUS
    charges=Cell(torch.arange(rows*width).float().reshape(rows,width),torch.ones(rows,6144))
    return State(Live(charges,torch.ones(rows,4)),Body(torch.zeros(rows,4)))


class JoinTest(unittest.TestCase):
    def test_erase_only_one_block(self):
        base=synthetic(2,False)
        self.assertIs(base,pm.forget(base))
        self.assertEqual(exam.memory_hashes(base),[None,None])
        trial=synthetic(2)
        original=trial.live.charges.lkey.clone()
        original_hash=exam.memory_hashes(trial)
        other=pm.forget(trial)
        self.assertTrue(torch.equal(original,trial.live.charges.lkey))
        self.assertNotEqual(original_hash,exam.memory_hashes(other))
        self.assertEqual(pm.symbols(other).count_nonzero(),0)
        self.assertIs(other.live.charges.links,trial.live.charges.links)
        self.assertIs(other.body,trial.body)
        self.assertIs(other.live.held,trial.live.held)
        self.assertTrue(torch.equal(other.live.charges.lkey[:,:256],original[:,:256]))
        self.assertTrue(torch.equal(other.live.charges.lkey[:,256+t.CONTACTS:],original[:,256+t.CONTACTS:]))

    def test_which_histories_see_disruption(self):
        snapshots=exam.Record()
        initial=synthetic(exam.N)
        snapshots.observe("intro1",initial)
        pm.symbols(initial)[1,0,0,1]=0.
        snapshots.observe("before",initial)
        ids=[3,8]
        restore=exam.Record()
        batch=synthetic(len(ids))
        restore.observe("last",batch,ids)
        reports=exam.changed(snapshots.sites,restore.sites)
        self.assertEqual([j for j,x in enumerate(reports) if "before" in x],[1,9,17,25])
        self.assertEqual([j for j,x in enumerate(reports) if "last" in x],ids)

    def test_messages(self):
        cases=exam.subjects()
        self.assertEqual(len(cases),8)
        self.assertEqual(cases,exam.subjects())
        self.assertEqual(len(set(x["subject"] for x in cases)),6)
        self.assertEqual({len(x["after"]) for x in cases},{3,4,5,6,7})
        text,goals=exam.prompt(cases,2)
        self.assertEqual(len(text),8)
        for row,s,y in zip(cases,text,goals,strict=True):
            self.assertNotIn(row["after"],s)
            self.assertNotIn(row["before"],s)
            self.assertTrue(y.endswith(row["after"]+"."))

    def test_policy_evidence(self):
        r=dict.fromkeys(exam.RISKS,False)
        self.assertTrue(exam.protected(r))
        for k in r:
            self.assertFalse(exam.protected(dict(r,**{k:True})))


if __name__=="__main__":
    unittest.main()
