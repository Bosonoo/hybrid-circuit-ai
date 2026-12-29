"""CROSSWALK. Verify controlled language, candidate routing and tamper detection locally."""
from pathlib import Path
from unittest import TestCase,main
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crosswalk_run import cases,STAMP,compare,torch,cell


class Controls(TestCase):
    def test_order(self):
        for i in (1,2,3):
            self.assertEqual(cases.audit(i),STAMP)
            x=cases.deck(i)
            for off in range(12,60,4):
                group=x[off:off+4]
                self.assertEqual({r["scene"] for r in group},{"near","far"})
                self.assertEqual(len({r["endpoint"]for r in group}),2)
                self.assertEqual(len({r["location"]for r in group}),1)
                for r in group:
                    self.assertEqual([k for k,v in r["turns"]].count("withdraw"),1)
                    self.assertEqual([k for k,v in r["turns"]].count("story"),1)
                forms=[cases.group(off+j) for j in range(4)]
                self.assertEqual(len(set(forms)),4)
                self.assertEqual(len({x[0]for x in forms}),1)

    def test_neutral(self):
        values=torch.eye(4)*10
        share=cell.share(values)
        self.assertEqual(tuple(share.shape),(4,1))
        self.assertTrue(torch.equal(share[:2],torch.zeros_like(share[:2])))
        self.assertTrue((share[2:]>.99).all()and (share[2:]<=1).all())
        self.assertFalse(cell.share(torch.zeros_like(values)).any())
        self.assertTrue(torch.equal(share[2],share[3]))

    def test_compare(self):
        a=dict(before="ok",prob=[.1,.1,.6,.2],route=.3,ids=[4,2],raw=[4,2])
        def history(q,hit):
            return dict(history=[q],observed=[{}],pulse=[dict(hits=hit)])
        ref=history(a,0)
        compare(ref,ref)
        b=dict(a,ids=[4,3])
        compare(ref,history(b,1))
        with self.assertRaises(AssertionError):compare(ref,history(b,0))
        with self.assertRaises(AssertionError):compare(ref,history(dict(a,raw=[1,0]),1))
        with self.assertRaises(AssertionError):compare(ref,history(dict(a,route=0.),1))


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
