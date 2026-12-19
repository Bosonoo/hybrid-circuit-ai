"""Isolated active/invalid/closure tests, without a checkpoint."""
import unittest

import torch
import clause as c
from clause_exam import held,LABELS
from preface import Initiation


def pulse(net):
    m=net.__new__(net)
    torch.nn.Module.__init__(m)
    m.mode="late"
    m.code=c.z.codebook(11)
    m.ending=torch.zeros(c.t.VOCAB)
    m.ending[5]=1.
    m.launch=Initiation()
    m.onset=torch.nn.Linear(c.z.FEATURES,2*c.t.ROWS)
    m.preference=torch.nn.Linear(c.d.CODE_WIDTH,1)
    for p in m.parameters():
        torch.nn.init.zeros_(p)
    return m


class Clauses(unittest.TestCase):
    def test_bank(self):
        draft=torch.arange(2*c.t.CONTACTS,dtype=torch.float).view(2,-1)
        before=draft.clone()
        row=torch.zeros(2,c.t.ROWS)
        row[:,3]=1.
        backup=torch.full((2,c.WORD),-1.)
        q=c.rollback(draft,row,backup,torch.tensor([[False],[True]]))
        self.assertTrue(torch.equal(draft,before))
        expected=before.clone()
        c.bank(expected)[1,3]=-1.
        self.assertTrue(torch.equal(q,expected))

    def test_scope(self):
        # A second, withdrawn write should leave the first accepted draft.
        for family in (c.ClauseCore,c.ReopenCore):
            net=pulse(family)
            key=torch.zeros(2,c.BASE+c.ADDED)
            state=key[:,:c.BASE].split(c.COLUMNS,1)
            c.bank(state[4])[:,0]=3.
            c.bank(state[4])[:,1]=4.
            scratch=key[:,c.BASE:].split(c.LENS,1)
            scratch[4][:,1]=1.
            scratch[-1][:]=1.
            light=torch.zeros(2,c.t.VOCAB)
            light[:,0]=1.
            with torch.no_grad():
                extra,_,_=net.contact(key,light,torch.tensor([True,False]))
            self.assertTrue(torch.equal(extra[1],key[1,c.t.PREVIOUS:]))
            self.assertFalse(extra[0,-c.ADDED:].any())
            out=c.bank(extra[:,:c.t.CONTACTS])
            self.assertFalse(out[0,1:].any())
            self.assertTrue(torch.all(out[0,0]==(3. if family.scoped else 0.)))

    def test_prefix(self):
        net=pulse(c.ClauseCore)
        key=torch.zeros(1,c.BASE+c.ADDED)
        for tick,symbol in enumerate([10,11,12,13,5]):
            now=torch.zeros(1,c.t.VOCAB)
            now[0,symbol]=1.
            if tick==4:
                key[:,c.da.BASE-1]=1.
            with torch.no_grad():
                next_key,_,_=net.contact(key,now,torch.tensor([True]))
            key=torch.cat((key[:,:c.t.PREVIOUS],next_key),1)
            if tick==1:
                expected=key[:,c.z.CUT:c.d.BASE].clone()
        self.assertTrue(torch.equal(key[:,c.z.CUT:c.d.BASE],expected))

    def test_fresh(self):
        scenes=list(held())
        self.assertEqual(len(scenes),6)
        names=[v for s in scenes for k in "abcde" for v in s[k]]
        self.assertEqual(len(set(names)),240)
        self.assertEqual(set(map(len,names)),{5,6})
        for row in scenes:
            self.assertEqual(tuple(a["label"] for a in row["cases"]),LABELS)
            for group in row["cases"]:
                self.assertEqual(len(set(group["requests"])),8)
                self.assertEqual(len(set(map(len,group["requests"]))),1)
                self.assertTrue(all(s[0:group["before"]-3]==row["cases"][0]["requests"][i][0:group["before"]-3]
                                    for i,s in enumerate(group["requests"])))


if __name__=="__main__":
    unittest.main()
