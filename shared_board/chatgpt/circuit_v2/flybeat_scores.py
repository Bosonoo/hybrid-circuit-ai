"""FLYBEAT. Preserve the failed replay and separate it from exact matches."""
from collections import defaultdict
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import flybeat_aligned as f
from test_flybeat_public import grade


def hashed(p):return report.FILES[p.as_posix()]


def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in f.cell.FAMILIES:
            for r in f.KINDS:
                p=f.site(Path(),i,a,r)
                if not(report.DATA/p/"replay.json").is_file():continue
                x,y=[report.read(p/(w+".json"))for w in ("exam","replay")]
                v=x["proof"]
                d=dict(seed=i,arm=a,route=r)
                assert v==y["proof"]and v["code"]==f.code()and d.items()<=v.items()
                root,u=f.origin(Path(),i,a,r)
                before,repeated=[report.read(root/(n+".json"))["proof"]for n in ("fit","repeat")]
                assert before==repeated and before["code"]==u.code() and before["last"]==v["model"]
                assert v["source"]==hashed(root/"repeat.json")
                assert v["opening"]==f.seal((report.DATA/p/"initial.npy").read_bytes())
                if v["fixture"]:
                    q=f.prior.site(Path(),i,a,r)/"exam.json"
                    earlier=report.read(q)["proof"]
                    assert v["fixture"]["first"]==hashed(q)and earlier["code"]==f.prior.code()
                    assert all(z["choices"]==v["rows"][k]["choices"]for k,z in earlier["rows"].items())
                    t["fixtures"].append(dict(**d,**v["fixture"],choices_same=1))
                t["fits"].append(dict(**d,**{k:v[k]for k in("source","model","saved","opening","inputs","recognised")},
                    scripts=f.seal(json.dumps(v["code"],sort_keys=True).encode()),exam=hashed(p/"exam.json"),
                    replay=hashed(p/"replay.json"),seconds=x["seconds"],again=y["seconds"]))
                for n in range(1,9):
                    row=v["rows"][str(n)]
                    assert all(len(x)==180 for x in row["choices"]+row["margin"])
                    for e in range(30):
                        vals=[x[e*6:e*6+6]for x in row["choices"]]
                        margins={s+str(j):v0[6*e+j]for s,v0 in zip(("lit","one","nine"),row["margin"])for j in range(6)}
                        t["sweeps"].append(dict(**d,width=n,event=e,trace=v["traces"][str(n)],lit=vals[0],
                            **{"blank"+str(k):vals[k]for k in range(1,10)},**margins))
    grade(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for j in range(0,len(rows),2400):
            report.output("flybeat_%s_%03d.csv"%(k,1+j//2400),rows[j:j+2400])
    print("FLYBEAT",len(t["fits"]),t["agreement"])


if __name__=="__main__":emit()
