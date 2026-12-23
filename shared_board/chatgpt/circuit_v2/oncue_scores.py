"""ONCUE. Verify each observation against the unchanged context and probability trace."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import oncue_run as v
from oncue_run import w,r
from oncue_totals import counts,KINDS
import report

H=report.DATA.resolve()


def read(p):return report.read(p.relative_to(H))


def study(t,i):
    p=H/f"v2oncue{i}"
    if not (p/"replay.json").is_file():return
    exam=read(p/"exam.json")
    again=read(p/"replay.json")
    key=exam["proof"]
    assert key==again["proof"] and key["reader"]==w.digest(Path(v.__file__))
    assert key["seed"]==i and key["prompts"]==w.stamp(v.alternatives(H))
    base=H/f"v2ferrule{i}"
    ref=read(base/"exam.json")["proof"]
    assert ref==read(base/"replay.json")["proof"]and key["context"]==w.digest(base/"exam.json")
    assert key["replay"]==ref["code"]==w.digest(Path(v.before.__file__))
    assert all(ref[k]==value for k,value in key["identity"].items())
    assert len(key["panels"])==12
    for index in v.PARTS:
        name=r.name(index)
        raw=read(p/name)
        first=read(base/name)
        assert key["panels"][name]==w.digest(p/name)and w.digest(base/name)==ref["records"][name]
        assert raw["past"]==first["before"]and len(raw["branches"])==9
        _,k,g=index
        for j in range(9):
            pose=raw["branches"][str(j)]
            assert len(pose["items"])==first["n"]
            if not j:
                assert pose["head"]==first["story"]["start"]
                assert pose["logits"]==first["voltage"]
            t["proofs"].append(dict(seed=i,edit=KINDS[k],block=g,form=j,length=pose["words"],
                input=ref["records"][name],out=key["panels"][name],prefix=raw["past"],
                start=pose["head"],logits=pose["logits"]))
            for b,z in enumerate(pose["items"]):
                if not j:assert z["picked"]==first["story"]["ids"][b][0]
                n=12*g+b
                t["rows"].append(dict(seed=i,edit=KINDS[k],case=n,j=v.HELD[n//4],d=n%4,form=j,**z))
    t["study"].append(dict(seed=i,net=ref["net"],lines=key["prompts"],context=key["context"],
        source=key["reader"],ticks=key["ticks"],seconds=exam["seconds"],repeat=again["seconds"],
        initial=exam["setup"],restored=again["setup"],exam=w.digest(p/"exam.json"),replay=w.digest(p/"replay.json")))
    counts(t,i)


def emit():
    t=defaultdict(list)
    for i in (1,2,3):study(t,i)
    for name,rows in t.items():
        for j in range(0,len(rows),550):
            report.output("oncue_%s_%02d.csv"%(name,j//550+1),rows[j:j+550])
    print("ONCUE",t["decision"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit()
