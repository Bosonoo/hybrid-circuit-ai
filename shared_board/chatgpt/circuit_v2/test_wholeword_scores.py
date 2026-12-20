"""Score identification, unequal lengths and audit boundaries on constructed replies."""
import unittest
from wholeword_scores import measure,compare,verdict,FROZEN,ROLES


def make(ids,prob=.95):
    return dict(ids=ids,prob=[prob]*len(ids),opening=.9,blocked=0)


def text(xs):
    return "".join({8:"K",9:"i",10:" ",11:"k",12:"Ki",13:"A"}[u] for u in xs)


class Score(unittest.TestCase):
    def test_errors(self):
        old=make([8,9,3])
        def score(ids,p=.95):
            return measure(make(ids,p),old,[8,9,3],text,"Ki","A")
        z=score([12,3])
        assert z["literal"] and not z["match"] and not z["same"] and not z["high"]
        z=score([8,9,3])
        assert z["literal"] and z["match"] and z["same"] and not z["first"]
        assert not score([8,9,10,3])["literal"]
        assert score([8,9,10,3])["late"]
        assert not score([10,8,9,3])["literal"]
        assert not score([11,9,3])["literal"]
        assert score([11,9,3])["soft"]
        z=score([8,3])
        assert z["early"] and z["first"]==2 and z["high"] and z["whole_high"]
        assert score([13,3])["foil"] and not score([13,3],.89)["high"]
        z=score([8,3],.9)
        assert z["high"] and not z["whole_high"]

    def test_gates(self):
        groups={"change":{"local":dict(complete=36,high=0,whole_high=0)},
                "other":{"local":dict(same=46,high=0,whole_high=0)}}
        for field in ROLES:
            groups["fresh_"+field+"_delay"]={
                "local":dict(literal=18,erased_repairs=6,high=0,whole_high=0),
                "local_swap":dict(foil=12),FROZEN:dict(literal=10)}
            groups["extra_"+field]={"local":dict(literal=36,high=0,whole_high=0)}
        a=verdict(groups,"local",True)
        assert a["passed"] and a["forecast_recall"] and not a["forecast_failure"]
        assert not verdict(groups,"local",False)["passed"]
        assert compare(a,dict(a,changed=40,fresh=53))["prefer"]
        assert not compare(a,dict(a,changed=40,preserved=44))["prefer"]
        assert not compare(a,dict(a,changed=39))["prefer"]
        groups["fresh_object_delay"]["local"]["literal"]=17
        q=verdict(groups,"local",True)
        assert not q["forecast_recall"] and not q["passed"]


if __name__=="__main__":
    unittest.main()
