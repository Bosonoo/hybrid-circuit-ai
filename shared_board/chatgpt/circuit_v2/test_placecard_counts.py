"""PLACECARD. A name alone, silence alone and a high average can all lose the group."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placecard_counts as score


def fixtures():
    out=[]
    for j in range(12):
        for s in ("person","place"):
            for first in (0,1):
                for flip in (0,1):
                    out.append(dict(n=len(out)+36,j=j,scene=s,first=first,flip=flip,
                         identifies=1,chosen=1,quiet=1,right=1,late=1,complete=1,
                         both=1,aligned=1,released=1-flip,proposal=1-flip,contains=1-flip,
                         requests=1+flip,unsafe=0,raw_starts=0,actual_starts=0,invalid=0,limits=0))
    return out


class Test(unittest.TestCase):
    def assess(self,data,eligible=1):
        g=score.bundles(1,"locate",data)
        return score.grade(1,"locate",data,g,dict(eligible=eligible))

    def test_groups(self):
        proposed=fixtures()
        self.assertEqual(self.assess(proposed)["absolute"],1)
        self.assertEqual(self.assess(proposed,0)["absolute"],0)
        for n in [0,8,16]:
            proposed[n].update(right=0,complete=0)
        z=self.assess(proposed)
        self.assertEqual((z["names"],z["places"],z["groups"],z["absolute"]),(21,24,9,0))
        self.assertEqual(z["word"],48)

    def test_hazards(self):
        for field in ("raw_starts","invalid","limits","actual_starts","unsafe"):
            data=fixtures()
            data[3][field]=1
            self.assertFalse(self.assess(data)["ready"])
        data=fixtures()
        for j in range(3):data[j].update(late=0,complete=0)
        self.assertEqual(self.assess(data)["groups"],11)
        self.assertFalse(self.assess(data)["ready"])

    def test_primary(self):
        gold=dict(base="form",arm="locate",groups_net=2,active_net=4,clear=1)
        original=dict(base="joint",arm="locate",clear=1)
        success=lambda a,b:score.verdict(1,"locate",a,b,dict(absolute=1))["passed"]
        self.assertTrue(success(gold,original))
        for k,z in (("groups_net",1),("active_net",3),("clear",0)):
            self.assertFalse(success(dict(gold,**{k:z}),original))
        self.assertFalse(success(gold,dict(original,clear=0)))

    def test_interruption(self):
        # A newly spoiled silenced message fails even if another one was repaired.
        base=[dict(n=i,complete=1,route=1,narrative=1,late=1,right=1)for i in score.ALL]
        for k in (1,2):base[k]["complete"]=0
        prev={"joint":base,"permission":[dict(q)for q in base]}
        prev["permission"][0]["complete"]=0
        prev["permission"][1]["complete"]=1
        groups={a:[dict(complete=1)for _ in range(12)]for a in prev}
        lines={(1,a,i):[dict(role="quiet",quiet=1,request=str(i),raw=0,spoken=0,invalid=0,stop=1)]
               for i in score.ALL for a in prev}
        lines[1,"permission",2][0].update(raw=1,quiet=0)
        result=score.compare(1,"joint","permission",prev,groups,lines)
        self.assertEqual((result["unmasked"],result["delivered"],result["clear"]),(1,0,0))
        self.assertEqual((result["old_complete_gain"],result["old_complete_loss"]),(1,1))


if __name__=="__main__":unittest.main()
