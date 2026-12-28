"""BALLOTBOXRLIVE. Require both language gates and trace matched quartet changes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ballotbox_live_counts import rows,buckets,verify,changed

PREFIX="ballotboxrlive"
OLD="ballotboxlive"


def transition():
    scores=[]
    old,latest=[buckets(rows("orders",s),"seed","phase")for s in (OLD,PREFIX)]
    runs={r["seed"]:r for r in rows("runs",OLD)}
    gates={r["seed"]:r for r in rows("gate",PREFIX)}
    for r in rows("runs",PREFIX):
        i=r["seed"]
        assert r["original"]==runs[i]["original"]and r["control"]==runs[i]["control"]
        assert old[i,"before"]==latest[i,"before"]
        sets=[latest[i,"before"],old[i,"after"],latest[i,"after"]]
        for u,v,w in zip(*sets,strict=True):
            for k in ("seed","j","target","case","wording","test","order","prompt"):
                assert u[k]==v[k]==w[k]
        coded=[]
        for data in sets:
            results=[]
            group=buckets(data,"wording","test","j")
            assert len(group)==72
            for k,subset in sorted(group.items()):
                assert sorted(v["order"]for v in subset)==[0,1,2,3]
                results.append({name:int(all(v[name]for v in subset))for name in ("preference","ok","whole")})
            coded.append(results)
        winner=coded[-1]
        g=gates[i]
        for a,base in zip(("original","focus"),coded[:2],strict=True):
            for m in ("preference","ok","whole"):
                result=changed(base,winner,m)
                assert result["before"]+result["repairs"]-result["spoils"]==result["after"]
                scores.append(dict(seed=i,reference=a,metric=m,n=72,**result,pass_both=g["screen"]*g["challenged"]))
    return scores


def check():
    verify(PREFIX,"ballotboxr","guide")
    assert list(rows("transition",PREFIX))==transition()


if __name__=="__main__":check()
