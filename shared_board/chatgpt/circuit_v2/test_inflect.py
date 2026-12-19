import unittest
import torch
import echoes
import inflect as m
import inflect_scores as scores


class TestInflect(unittest.TestCase):
    def test_old_supported_contact_has_precedence(self):
        cell=m.Alternate()
        with torch.no_grad():
            for p in cell.parameters():
                p.zero_()
            cell.reference[:,-1]=2.
            cell.weight[1,1]=.9
            cell.correct.weight[2,0]=.8
            cell.limits[2,2]=.8
            cell.limits[2,-1]=.05
        x=torch.zeros(4,m.CELLS)
        x[:,0]=torch.tensor([1.,1.,.8,.02])
        x[1,1]=1.
        actual=cell(x)
        self.assertEqual(actual.shape,(4,2*m.K))
        self.assertEqual(actual.count_nonzero(),2)
        self.assertEqual(actual[0,2],.8)
        self.assertEqual(actual[1,1],.9)
        cell.shift=1
        shifted=cell(x)
        self.assertEqual(shifted[0,3],.8)
        self.assertEqual(shifted[1,1],.9)
        with torch.no_grad():
            cell.limits.zero_()
        self.assertEqual(cell(x).count_nonzero(),1)

    def test_mask_and_intermediate_silence(self):
        active=torch.tensor([1,1,0,1],dtype=torch.bool)
        trace=torch.zeros(4,41)
        trace[0,8]=1.
        symbol=torch.zeros_like(trace)
        symbol[:3,0]=1.
        symbol[3,1]=1.
        edge=m.separator(trace,symbol,active)
        self.assertEqual(edge.tolist(),[False,True,False,False])
        c=torch.arange(80.).reshape(4,20)
        self.assertTrue(torch.equal(echoes.clear(c,echoes.separator(trace,symbol,active)),m.clear(c,edge)))
        self.assertEqual(m.clear(c,edge)[1].count_nonzero(),0)
        self.assertTrue(torch.equal(m.clear(c,edge)[2],c[2]))

    def test_chance_to_read_is_not_a_pass(self):
        samples=[dict(label=label,n=240,form=form,positive=True,**{k:0 for k in scores.DIRECT if k!="n"})
                 for form in range(2) for label in scores.LEADS]
        self.assertFalse(any(r["gate"] for r in scores.onsets(samples,False)))
        samples[0].update(exact=239,right=239)
        samples[8].update(exact=240,right=240)
        passed={r["label"]:r["gate"] for r in scores.onsets(samples,False)}
        self.assertTrue(passed["plain"])
        samples[8]["other"]=1
        self.assertFalse(any(r["gate"] for r in scores.onsets(samples,False)))
        with self.assertRaises(AssertionError):
            list(scores.onsets(samples[:-1],False))
