import unittest
import torch
import restate as rs


class RepeatAddress(unittest.TestCase):
    def test_must_really_approve_a_unique_write(self):
        # approval, denied, two writers, empty, draft mismatch, unrelated change,
        # unsupported weak onset and no aperture
        n=8
        old=torch.zeros(n,6,2,3)
        old[:,1,0,2]=1.
        old[3].zero_()
        new=old.clone()
        new[5,2,0,0]=1.
        draft=old.clone()
        draft[4,1,0,1]=1.
        current=torch.zeros(n,6)
        current[:,1]=1.
        current[2,0]=1.
        current[6,1]=.55
        current[7,1]=0.
        decision=torch.ones(n,1)
        decision[1]=-1.
        result=rs.confirmed(current,decision,old,draft,new)
        self.assertEqual(result[0,1],1.)
        self.assertEqual(result.sum(),1.)

    def test_write_contacts_never_confuse_read_or_spelling_phase(self):
        spots=torch.zeros(4,2,rs.t.ROWS,rs.t.SITES)
        spots[0,0,5,0]=1.
        spots[1,1,2,0]=1.
        spots[2,0,1,4]=1.
        spots[3,1,1,3]=1.
        extra=torch.cat((torch.zeros(4,rs.t.CONTACTS),spots.flatten(1),torch.ones(4,19)),1)
        route=rs.written(extra)
        self.assertEqual(route.shape,(4,6))
        self.assertEqual(route[0,5],1.)
        self.assertEqual(route.sum(),1.)
