"""TURNPAIRS. Compare generated order to the signed task labels of the original decks."""
from pathlib import Path
import sys,hashlib
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_turnpairs_public as q
from flycontact_scores import report,hashed


def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        deck=Path("v2foreshadow"+str(i))
        saved=Path("v2whetstonecpu"+str(i))/"collect.json"
        spec=report.read(saved)["proof"]["config"]
        meta=report.read(deck/"deck.json")
        assert spec["picks"]==q.expected(i)and spec["study"]==hashed(deck/"deck.json")
        assert spec["data"]==meta["payload"]["dialogue.i16"]
        assert i==meta["seed"]==spec["seed"]
        assert meta["payload"]["forecast.i16"]==hashlib.sha256((report.DATA/deck/"forecast.i16").read_bytes()).hexdigest()
        assert hashlib.sha256((report.DATA/deck/"dialogue.i16").read_bytes()).hexdigest()==spec["data"]
        labels=np.fromfile(report.DATA/deck/"forecast.i16",dtype="<i2").reshape(1024,16,4,5)
        x=np.fromfile(report.DATA/deck/"dialogue.i16",dtype="<i2").reshape(1024,16,320)
        use=labels[...,4]!=-100
        assert np.array_equal(use.sum(2),(x==2).sum(2))
        assert not np.any(use[:,:,1:]&~use[:,:,:-1])
        ix,j,k=np.nonzero(use)
        assert (x[ix,j,labels[ix,j,k,0]]==2).all()
        code=labels[...,4].tolist()
        data=[[tuple(z for z in v if z!=-100) for v in row]for row in code]
        assert data==q.events(i)
        t["runs"].append(dict(seed=i,deck=spec["study"],source=hashed(saved),labels=meta["payload"]["forecast.i16"],
              visits=spec["data"],matched=sum(map(len,data)),picks=len(spec["picks"])))
        q.grade(t,i,data)
    return t


def emit():
    t=collect()
    for k,rows in t.items():report.output("turnpairs_"+k+"_001.csv",rows)
    print("TURNPAIRS",len(t["runs"]),len(t["sequences"]))


if __name__=="__main__":emit()
