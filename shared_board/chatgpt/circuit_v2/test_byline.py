"""The examiner must not feed any answer into a BYLINE question."""
from unittest import TestCase
import torch
from byline_cases import word,grade,DOSES,note,prompt
from byline_run import cross,bank_changes,ids,tape


def state(n):
    a=torch.arange(12).float()[:,None]+n
    z=torch.zeros(12,1)
    return ((a,z),(a.expand(12,6144),z),(a.expand(12,6144)+11,z))


class Reader:
    def net(self,tokens,s):
        return None,tuple(tuple(v+tokens for v in layer) for layer in s)


class Source(TestCase):
    def test_words(self):
        for k in (0,1):
            for j in range(12):
                self.assertNotEqual(word(j),word(j^1))
                self.assertIn(word(j),prompt(k,j))
                for d in DOSES:
                    self.assertEqual(note(k,j,d).count(word(j)),5 if d=="five" else 1)
                    self.assertNotIn(word(j^1),note(k,j,d))
        r=[dict(reason="end",text=word(j),ids=[10],blocked=0) for j in range(2)]
        self.assertEqual(grade(r,0,True)["both"],1)
        self.assertEqual(grade(r,0,False)["both"],0)
        r[0]["reason"]="limit"
        self.assertEqual(grade(r,0,True)["both"],0)

    def test_compartments(self):
        a,b=state(0),state(50)
        self.assertEqual(bank_changes(a,cross(a,b,"live")),0)
        self.assertEqual(bank_changes(a,cross(a,b,"both")),2*6144*12)
        self.assertEqual(bank_changes(a,cross(a,b,"rolling")),6144*12)
        r=cross(a,b,"rivet")
        self.assertEqual(float(r[-2][0][0,3]),51.)
        self.assertEqual(float(r[0][0][0,0]),0.)
        self.assertTrue(torch.equal(a[-1][0],r[-1][0]))
        self.assertTrue(torch.equal(a[-2][0],cross(a,b,"sham")[-2][0]))

    def test_end(self):
        a=state(0)
        seq=[ids(dict(ids=[9],reason=("limit" if j%2 else "end"))) for j in range(12)]
        b=tape(Reader(),a,seq)
        self.assertEqual(b[0][0].flatten().tolist(),[j+9+(0 if j%2 else 3) for j in range(12)])
        with self.assertRaises(AssertionError):
            tape(Reader(),a,[[1,3]]*12)
