"""Both variation axes, paired vetoes and inherited decisions."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import organist_counts as study
import organist_run as app
from organist_cases import practice,pin,audit


def example():
    s={}
    for a in study.ARMS:
        for p in (*study.CHALLENGE,*study.OLD,"early","late","direct_stories"):
            s[a,p]=dict(all=18 if a=="both"else 12,role_plus=14,role_minus=2,
                withheld_plus=12,withheld_minus=0,unwanted=0,withheld_loss=0,
                active_loss=0,inner_loss=0,inner=16,story=22)
    return s


class Check(unittest.TestCase):
    def test_splits(self):
        for i in range(1,4):
            p=audit(i)
            self.assertEqual(app.fit.STAMP[i-1],pin(p))
            self.assertEqual(study.audit(i),app.STAMP)
            self.assertEqual(len(set(p["lessons"])),4)
            self.assertEqual(3072,p["job"])
            self.assertEqual(768,p["cancel"])
            self.assertEqual(sum(len(study.schedule(i,j))for j in range(24)),3456)
            for j in range(24):
                self.assertEqual(sum(r[0]=="reserved"for r in study.schedule(i,j)),16)
            self.assertEqual(practice(i,"control"),study.cases.old.practice(i))

    def test_unchanged(self):
        c=study.cases
        for j in range(24):
            for panel in c.old.PANELS:
                self.assertEqual(c.block(1,j,panel),c.old.block(1,j,panel))
            trial=c.block(1,j,"reserved")
            self.assertEqual(len(set(c.pin(r[0])for r in trial)),16)
            for b in (0,1):
                self.assertTrue(all(c.old.bag(t)==c.old.bag(trial[b])for t in trial[b::2]))

    def test_priority(self):
        self.assertEqual(study.decide(example())["advance"],1)
        for p,k,x in (("known","withheld_loss",1),("purposes","unwanted",1),("reserved","all",17),
                      ("fresh","role_minus",3),("novel","active_loss",3),("direct_stories","story",21),
                      ("native","inner_loss",3),("early","inner",15),("late","inner",15),
                      ("familiar","unwanted",1)):
            a=example()
            a["both",p][k]=x
            self.assertEqual(study.decide(a)["advance"],0,(p,k))
        for b in ("choice","quiet"):
            a=example();a[b,"reserved"]["all"]=19
            self.assertEqual(study.decide(a)["advance"],0)
        x=example()
        x["quiet","fresh"]["withheld_minus"]=1
        self.assertEqual(study.decide(x)["cancel"],0)


if __name__=="__main__":unittest.main()
