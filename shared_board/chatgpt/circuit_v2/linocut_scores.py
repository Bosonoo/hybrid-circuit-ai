"""Check demonstration, motion, branch integrity and reverse-order replay."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from linocut_run import site,cell,code,cases,fit,scripts,stamp,np
from linocut_totals import analyse,ARMS,ok
import report


def study(t,i):
    p=site(Path("."),i)
    if not (report.DATA/p/"replay.json").is_file():return
    first,again=[report.read(p/(f+".json"))for f in ("exam","replay")]
    z=first["proof"]
    assert z==again["proof"] and z["scripts"]==scripts() and cell.ARMS==ARMS
    deck=list(cases())
    assert z["study"]==code(deck)=="f8055ab84c647597e65e915c6cd1ecf019e01c07f84b8538cba532e868d8cb56"
    weights,ref=fit(i)
    assert ref==z["fit"] and (report.DATA/p/"pen.f32").read_bytes()==weights.tobytes()
    t["fits"].append(dict(seed=i,study=z["study"],method=code(z["scripts"]),
              demo=ref["trajectory"],basis=ref["coil"],coeff=ref["params"],n=ref["n"],ticks=ref["ticks"],
              dimension=ref["values"],practice=ref["exposures"],offset=ref["teacher"],ridge=ref["ridge"],
              exam=report.FILES[(p/"exam.json").as_posix()],replay=report.FILES[(p/"replay.json").as_posix()],
              seconds=first["seconds"],rerun=again["seconds"],**{"mse"+str(k):v for k,v in enumerate(ref["fit_error"])}))
    for a in ARMS:
        for j,v in enumerate(z["rows"][a]):
            c=deck[v["idx"]]
            assert v["scene"]==code(c) and v["seed"]==i and v["arm"]==a
            assert (v["subject"],v["diameter"])==(c["scenes"][v["part"]][0],c["scenes"][v["part"]][1][2])
            assert v["family"]==c["family"] and v["side"]==c["side"]
            t["items"].append(dict(**v,pressed=int(bool(v["snapshot"])),done=ok(v)))
    analyse(t,i)


def results():
    t=defaultdict(list)
    for i in (1,2,3):study(t,i)
    return t


def emit():
    t=results()
    for k,v in t.items():
        for j in range(0,len(v),400):report.output("linocut_%s_%02d.csv"%(k,j//400+1),v[j:j+400])
    print("LINOCUT",len(t["items"]),t["decision"])


if __name__=="__main__":emit()
