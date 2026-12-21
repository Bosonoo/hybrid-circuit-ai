"""Test the boundary between an assigned opening and an actual body."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import exemplar_scores as a


class Example(unittest.TestCase):
    def test_counter(self):
        p=a.issue.POSITIONS[0]
        v=a.issue.THINGS[-1]
        q=a.issue.FRESH[0].format(j=p,o=v)
        episode=[]
        for n in a.issue.NAMES[:2]:
            line=a.issue.FIRST[0].format(j=p,o=v,n=n)
            u=a.recognize(q,line)
            self.assertEqual(u,dict(job=p,item=v,name=n))
            body=("Field. "*901)+n+" brought the "+v+"."
            episode.append(dict(**u,body=body,story=line+" "+body,topic="job",
                 line=line,turns=[(1,q),(2,line+" "+body)],prompt=q,double=0))
        v=a.text_score(*episode)
        self.assertEqual([v[k] for k in ("past_both","past_all","role","occupation_question","varied_body")],[1,0,0,1,0])
        with self.assertRaises(AssertionError):
            a.recognize(q,"This is unrelated.")

    def test_end(self):
        x=np.array([0,1,9,3,2,12,3,0,1,9,3,2,12,3,0,0],np.uint16)
        self.assertEqual(list(a.episodes(x)),[(0,7),(7,14)])
        with self.assertRaises(AssertionError):
            list(a.episodes(x[:12]))


if __name__=="__main__":
    unittest.main()
