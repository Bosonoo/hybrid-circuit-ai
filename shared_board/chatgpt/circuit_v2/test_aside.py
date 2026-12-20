"""Attribution counts, paired cases and selective recovery."""
from unittest import TestCase
import numpy as np
from aside_cases import check,panel
from aside_run import LOCK,THRESHOLD
from aside_scores import decisions,measure,differences


class TestAside(TestCase):
    def test_layout(self):
        self.assertEqual(check(),LOCK)
        deck=list(panel())
        self.assertEqual(len({r["prompt"] for r in deck}),800)
        for row in deck[32:]:
            self.assertEqual(row["intent"],deck[row["reference"]]["intent"])

    def test_argmax_and_threshold(self):
        outcome,top=decisions(np.array([[.1,.2,.2,.5],[.02,.1,.02,.86]]))
        self.assertEqual(top.tolist(),[3,3])
        self.assertEqual(outcome.tolist(),[2,3])

    def test_changes(self):
        data=np.zeros((48,4,4))
        data[:,:,3]=1
        data[:20,0]=data[:20,2]=[.8,.2,0,0]
        r=measure(data,3,np.full(48,3),"tale_first")
        self.assertEqual((r["chosen"],r["lost"],r["peak_recover"],r["mean_recover"]),(28,20,0,20))
        before={("tale_first",3):dict(r,drop=12)}
        after={("tale_first",3):r,("note_first",3):dict(r,drop=7),("clean",3):dict(chosen=7)}
        u=differences({},before,after)
        self.assertEqual((u["mean"],u["peak"],u["selective"]),(1,0,1))
