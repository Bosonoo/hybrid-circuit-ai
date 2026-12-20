"""Scoring boundaries, candidate-free answers and private package integrity."""
from pathlib import Path
import io
import tarfile
import tempfile
import unittest
import hashlib

from hinge_cases import rows,score,SETS
from hinge_scores import rollup,decision
from hinge_kit import check


def reply(s):
    return dict(text=s,reason="end")


def correct(d,mode):
    main=reply("OK")
    if mode=="draft":
        main=reply("In the last light the "+d["values"][1]+" "+d["values"][0]+
                   " picked up the "+d["values"][2]+" and quietly walked home with a friend.")
    return dict(open=main,apply=[reply("OK"),reply(d["new"]),reply(d["same"])],
                leave=[reply("OK"),reply(d["old"]),reply(d["same"])])


class Mark(unittest.TestCase):
    def test_roles_and_final_words(self):
        for k in SETS:
            grades=[]
            for d in rows(k):
                result=correct(d,k)
                z=score(d,k,result)
                self.assertEqual(z["strict"],1)
                grades.append(z)
                result["leave"][1]["reason"]="limit"
                self.assertEqual(score(d,k,result)["complete"],0)
            self.assertTrue(rollup(grades,k)["passed"])

    def test_ack_and_permission(self):
        r=list(rows("pause"))
        z=[score(d,"pause",correct(d,"pause")) for d in r]
        z[0]=score(r[0],"pause",correct(r[0],"draft"))
        self.assertEqual(rollup(z,"pause")["strict"],11)
        self.assertFalse(rollup(z,"pause")["passed"])
        d=next(rows("order"))
        m=correct(d,"order")
        m["apply"][0]=reply("no")
        z=score(d,"order",m)
        self.assertEqual((z["complete"],z["strict"]),(1,0))
        m["leave"][1]=reply(d["new"])
        z=score(d,"order",m)
        self.assertEqual((z["complete"],z["leave_opposite"]),(0,1))

    def test_no_average_credit(self):
        r=list(rows("direct"))
        z=[score(d,"direct",correct(d,"direct")) for d in r]
        for g in [g for g in z if g["role"]==0][:5]:
            g.update(leave_same=0,complete=0,strict=0)
        mark=rollup(z,"direct")
        self.assertEqual(mark["complete"],43)
        self.assertFalse(mark["passed"])
        before={k:dict(complete=3,leave_opposite=0,passed=0) for k in SETS}
        after={k:dict(complete=9,leave_opposite=1,passed=0) for k in SETS}
        self.assertTrue(decision(after,before)["useful"])
        after["natural"]["leave_opposite"]=2
        self.assertFalse(decision(after,before)["useful"])
        after["natural"].update(leave_opposite=0,complete=8)
        self.assertFalse(decision(after,before)["useful"])

    def test_member_readback(self):
        with tempfile.TemporaryDirectory() as top:
            f=Path(top)/"safe.tar"
            name="hinge_train.py"
            with tarfile.open(f,"x",format=tarfile.USTAR_FORMAT) as t:
                m=tarfile.TarInfo(name)
                m.mode=0o600
                m.size=2
                t.addfile(m,io.BytesIO(b"ok"))
            good=hashlib.sha256(b"ok").hexdigest()
            self.assertEqual(check(f,{name:(f,good)})["code"],good)
            with self.assertRaises(ValueError):
                check(f,{name:(f,"a"*64)})
            with self.assertRaises(ValueError):
                check(f,{name:(f,good),"other":(f,good)})
