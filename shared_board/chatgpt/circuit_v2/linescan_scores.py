"""LINESCAN. No activations or actual text leave the private lab."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import linescan_run as r
from linescan_run import s,c,w
from education_scores import indexed,has


def collect(t,i,a):
    store=r.site(Path(),i,a)
    if not has(store/"exam.json"):return
    tag=dict(seed=i,arm=a)
    one,h=indexed(store/"exam.json")
    cfg=one["config"]
    d,prior,tokens,deck,letters,ref=r.source(report.DATA,i,a)
    # Producer PyTorch versions may differ on a read-only reporting host.
    prior["version"]=cfg["version"]
    assert cfg==prior and tokens==one["proof"]["token"]
    assert len(letters)==23 and len(ref)==114 and len(deck)==529
    other=store/"repeat.json"
    mark=dict(**tag,first=h,again="pending",confirmed=0)
    t["attempts"].append(mark)
    if not has(other):return
    two,second=indexed(other)
    assert cfg==two["config"]and one["proof"]==two["proof"]
    mark.update(again=second,confirmed=1)
    row=dict(cfg)
    row["sources"]=c.c.seal(row["sources"])
    t["runs"].append(dict(**row,seconds=one["seconds"],reverse=two["seconds"],proof=c.c.seal(one["proof"])))
    x=one["proof"]
    for u in tokens:t["tokens"].append(dict(**tag,**u))
    for j in s.POINTS:t["outputs"].append(dict(**tag,**x["checks"][str(j)]))
    for v in x["cells"]:
        data={k:round(value*1000000)if type(value)==float else value for k,value in v.items()}
        t["cells"].append(dict(**tag,**data))
    for v in x["decode"]:t["decode"].append(dict(**tag,**v))


def emit():
    t=defaultdict(list)
    for a in c.ARMS:
        for i in (1,2,3):collect(t,i,a)
    s.check(t)
    for k in (*s.RAW,*s.DERIVED):
        for j in range(0,len(t[k]),500):
            report.output(f"linescan_{k}_{j//500+1:03d}.csv",t[k][j:j+500])
    print("LINESCAN",len(t["runs"]),t["readable"])


if __name__=="__main__":emit()
