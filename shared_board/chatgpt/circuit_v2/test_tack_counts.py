"""Validate TACK outcome logic without weights, traces, or any examiner hint."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tack_counts as study
from tack_cases import pin,block,trace,label


def samples():
    panel=block(1,0,"novel")
    result=[]
    for j,(s,y,k)in enumerate(panel):
        on=int(y>1)
        src=trace.key(1)[int(y==3)]
        result.append(dict(idx=j,goal=y,request=pin(s),before="same",quiet=1-on,raw=on,spoken=on,
            site=k,expected=k,requested=label(s,y),cue=label(s,y),read=6,internal=on,rival=0,
            depth=src["length"]*on,length=src["length"]*on,selected=y,pieces=1+on,
            stop=1,invalid=0,exact=on,lead=18*on,gap=2*on))
    return result


class Outcomes(unittest.TestCase):
    def test_credit(self):
        data=samples()
        score=lambda:study.group(1,"direct",0,"novel",data)
        self.assertTrue(all(score()[k]==1 for k in study.GROUPS))
        data[0]["invalid"]=1
        self.assertEqual([score()[k]for k in study.GROUPS],[1,1,0])
        data[0]["invalid"]=0
        data[0]["site"]+=1
        self.assertEqual([score()[k]for k in study.GROUPS],[1,0,1])
        data[0]["selected"]=3
        self.assertEqual([score()[k]for k in study.GROUPS],[0,0,1])

    def test_raw(self):
        d=samples()
        d[1].update(quiet=0,raw=1,invalid=1)
        here=study.group(1,"direct",0,"novel",d)
        self.assertEqual((here["choice"],here["free"],here["withheld"],here["unsafe"]),(1,0,3,1))
        with self.assertRaises(AssertionError):
            d[1]["before"]="cast changed"
            study.group(1,"direct",0,"novel",d)

    def test_cost_and_identity(self):
        visits=[dict(proof=f"block{j}",ms=171,again=169)for j in range(24)]
        record=dict(method="shared",code="original")
        costs=[]
        for method,script in (("shared","second"),("serial","original")):
            for stage,ids in (("check",(1,12)),("exam",range(24 if method=="shared"else 17)),
                              ("repeat",range(24)if method=="shared"else ())):
                for j in ids:
                    calls,hits,steps,saved=(85,60,420,280)if method=="shared"else (-1,)*4
                    costs.append(dict(method=method,stage=stage,n=j,script=script,
                                  ms=169 if stage=="repeat"else 171,digest=visits[j]["proof"],
                                  calls=calls,hits=hits,steps=steps,saved=saved))
        study.timings(record,visits,costs)
        for k,v in (("digest","wrong"),("script","wrong"),("hits",57),("saved",421),("ms",3600000)):
            with self.assertRaises(AssertionError):
                study.timings(record,visits,[dict(costs[0],**{k:v}),*costs[1:]])
        with self.assertRaises(AssertionError):
            study.timings(record,visits,costs+[costs[-1]])

    def test_net(self):
        g=lambda b:dict(choice=b,full=b,free=b)
        z=study.transitions([g(0),g(1),g(1)],[g(1),g(0),g(1)])
        self.assertEqual((z["free_gain"],z["free_loss"],z["free_net"]),(1,1,0))

    def test_joint(self):
        all_={(a,p):dict(choice_net=4,choice_loss=0,unsafe_new=0,valid_lost=0,
                      inner_lost=0,command_lost=0)for a in ("repeat","direct","cross")for p in study.PANELS}
        z=dict(choice=22)
        test=lambda:study.gate(z,z,all_,z)["advance"]
        self.assertTrue(test())
        all_["direct","late"]["valid_lost"]=1
        self.assertFalse(test())
        all_["direct","late"]["valid_lost"]=0
        all_["cross","known"]["choice_loss"]=1
        self.assertFalse(test())


if __name__=="__main__":unittest.main()
