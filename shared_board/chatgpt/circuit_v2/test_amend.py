from pathlib import Path
from unittest import TestCase,main
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import amend_cases as m


class Codec:
    def encode(self,t):
        class Pieces:
            ids=[ord(x) for x in t[:3]]
        return Pieces()


def msg(t):
    return dict(text=t,reason="end",ids=m.enc(Codec(),t))


def tape():
    result={}
    for d in (0,1):
        x=result[str(d)]={"opening":[msg("Kip")]*m.N}
        for group in m.SETS:
            names=[msg(m.proposal(group,d,j)) for j in range(m.N)]
            ack=[msg("OK")]*m.N
            items=[msg(s["item"]) for s in m.rows("word")]
            x[group]=dict(copy=dict(now=names),
                real={"ack":ack,"break":ack,"now":names,"later":names,"item":items},
                maybe={"ack":ack,"break":ack,"now":x["opening"],"later":x["opening"]})
    return result


class Check(TestCase):
    def test_names(self):
        self.assertEqual(initials(m.OLD),initials(m.NEW))
        self.assertFalse(set(m.OLD)&set(m.NEW))
        self.assertEqual([n[1:] for n in m.OLD],[n[1:] for n in m.NEW])

    def test_complete(self):
        records=m.grade(tape(),Codec(),m.OLD)
        self.assertEqual([r["done"] for r in m.aggregate(records)],[24,24])

    def test_wrong_permission(self):
        v=tape()
        part=v["0"]["new"]
        part["maybe"]["now"]=part["real"]["now"]
        z=m.aggregate(m.grade(v,Codec(),m.OLD))[1]
        self.assertEqual((z["both"],z["imagined"],z["passed"]),(12,12,0))

    def test_stale(self):
        v=tape()
        part=v["1"]["familiar"]
        part["real"]["later"]=v["1"]["opening"]
        z=m.aggregate(m.grade(v,Codec(),m.OLD))[0]
        self.assertEqual((z["paired"],z["regressed"],z["both"]),(24,12,12))


def initials(words):
    return sorted(w[0] for w in words)


if __name__=="__main__":
    main()
