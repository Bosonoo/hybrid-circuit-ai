"""Destination diagnostics with synthetic evidence only."""
import unittest
import torch
from parlour_cases import cases,subjects,verify
from parlour_run import options
from parlour_scores import check,counts,paired


def line(choice=1,goal=1,arm="live"):
    x=[.01]*3
    x[choice]=.98
    return dict(stage="item",instruction=-1,arm=arm,choice=choice,goal=goal,
          write=x[0],chat=x[1],quiet=x[2],peak=.98,strict=1,frame="frame")


class TestParlour(unittest.TestCase):
    def test_prompts(self):
        self.assertEqual(verify()["n"],12)
        for d in subjects():
            for k in ("prop","name"):
                a,b=(list(cases(d,m+"_"+k)) for m in ("idea","edit"))
                self.assertEqual(a,b)
                self.assertEqual([v[2] for v in a],[1,0,0,1,1,2,2])
    def test_restore(self):
        p={q:torch.tensor([k]) for k,q in enumerate(("item","edit_ack","idea_ack"))}
        pos=options("edit_prop",p,{"edit_ack":["draft","item","edit_ack"]})
        self.assertIs(pos["input"],pos["live"])
        self.assertIsNone(pos["empty"])
        self.assertIs(pos["omitted"],p["item"])
        self.assertIs(pos["cross"],p["idea_ack"])
        self.assertEqual(int(pos["sham"]),1)
        pos["sham"].zero_()
        self.assertEqual(int(pos["live"]),1)
        self.assertEqual(options("edit_name",p,{}),{})
    def test_corrupt(self):
        main=[line(arm=n) for n in ("live","sham","omitted","input","empty")]
        data=dict(choices=main,controls=[dict(stage="item")])
        d=next(subjects())
        self.assertEqual(len(check(data,d)),5)
        main[1]=line(0,arm="sham")
        with self.assertRaises(AssertionError):
            check(data,d)
        main[1]=dict(line(arm="sham"),frame="other")
        with self.assertRaises(AssertionError):
            check(data,d)
    def test_quiet(self):
        a,b,c=line(),line(0),line(0,2)
        r=counts([a,b,c,line(2,1),line(2,2)])
        self.assertEqual((r["correct"],r["prohibited"],r["unsafe"],r["inactive"]),(2,1,2,1))
        self.assertEqual(paired(a,b)["lost"],1)
        self.assertEqual(paired(b,a)["fixed"],1)


if __name__=="__main__":
    unittest.main()
