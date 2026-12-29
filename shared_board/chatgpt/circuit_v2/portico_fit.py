"""PORTICO. Matched exposure on SUBTEXT Indirect with no new state or labels."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import portico_cell as cell
import subtext_fit as source
from portico_cell import TRAIN,PATHS,ALL,CUTS
from subtext_fit import (base,read,save,pin,sha,torch,setup,Floor,previous,STEPS,fingerprint,data)
ROOT="v2portico29"


def code():
    return dict(parent=pin(source.code()),cell=sha(Path(cell.__file__)),fit=sha(Path(__file__)))


def place(h,i,a=""):
    assert h.resolve()==h and h.is_dir()and i in (1,2,3)and a in ("",*TRAIN)
    d=h/ROOT/str(i)/a
    assert d.resolve()==d and all(not (p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,t):
    for d in (h/ROOT).iterdir():
        assert d.resolve()==d
        data.guard(d,t,16*2**20)
        assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())<752*2**20


@contextmanager
def reuse(a):
    # Scope the existing single-process training loop to the new reader.
    assert a in TRAIN
    original=base.place
    def dest(h,i,key=""):
        if key:
            assert key==a
            return place(h,i,key)
        return original(h,i)
    def create(i,arm):
        assert arm=="middlecov"
        return cell.create(i,a)
    def loss(m,v,b,arm):
        assert arm==a
        return source.OBJECTIVE(m,v,b,"equal")
    with patch.multiple(base,place=dest,guard=guard,code=code,ARMS=TRAIN,cell=SimpleNamespace(create=create),
                        sample=source.sample,lesson=loss):
        yield


def load(h,i,a):
    assert a in ALL
    if a=="local":
        return source.load(h,i,"indirect")
    arm="joint"if a in CUTS else a
    with reuse(arm):
        m,r=base.load(h,i,arm)
    cfg=r["cfg"]
    assert cfg["commands"]==data.LOCK[i-1][2]and cfg["subtext"]==pin(read(data.folder(h,i)/"material.json"))
    assert m.mode==arm and r["mark"]["file"]==read(place(h,i,arm)/"fit.json")["mark"]["file"]
    m.mode=a
    return m,r


def phase(h,i,mode):
    assert mode in ("pre","fit")
    prior=load(h,i,"local")[1]
    (paths,quotes),info=base.material(h,h/"v2inlet27",i)
    fresh,cfg=source.recipe(h,i,"indirect",quotes,info)
    assert all(prior["cfg"][k]==v for k,v in cfg.items())
    for a in TRAIN:
        t=time.monotonic()
        place(h,i,a)
        guard(h,t)
        print("PORTICO",i,a,mode,cfg["pieces"],flush=True)
        with reuse(a):
            base.fit(h,i,mode,a,(paths,(quotes,fresh)),cfg,t)
        guard(h,t)
    if mode=="fit":
        for a in TRAIN:
            doc=load(h,i,a)[1]
            assert doc["cfg"]==dict(prior["cfg"],arm=a,code=code())
            for p,r in zip(prior["rows"],doc["rows"],strict=True):
                assert all(r[k]==p[k]for k in ("step","batch","mirror","active","more","pieces","terms","voice"))
        print("PORTICO",i,"restart 10 and exact Indirect exposure verified",flush=True)


if __name__=="__main__":
    setup()
    for v in sys.argv[3:]:phase(Path(sys.argv[1]),int(v),sys.argv[2])
