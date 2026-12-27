"""Public recount of the matched words, statement, order, question and end substitutions."""
from pathlib import Path
import sys,csv,itertools
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unbraid_cases as u
from hemstitch_counts import ROOT,dump,proof

PINS=("bb95f827c01e5b8a1754be44a8564f229810a5cc49db3df92545535cbde10402",
      "d702d3e79a4c613cc3ffa0b613c42c94e586180f618965d9b82ff64d2028c2aa",
      "c2eed64a76a113ed888a3c6a9e39865be77f79102af885c3860b11c97d811401")
KEYS=("wait","holder","place","speech1","speech2","trace1","trace2","known1","known2",
      "fresh2","clean1","clean2","cleanread1","cleanread2","both1","both2","choice1","choice2",
      "one1","two2","before2","readinglevel1","readinglevel2")


def file(name):
    assert name in ("items","runs","summary","effects","agreement","decision")
    return ROOT/f"unbraid_{name}_001.csv"


def load(path):
    with path.open(encoding="ascii",newline="")as f:
        return list(csv.DictReader(f))


def tally(rows):
    groups=defaultdict(list)
    summary=[]
    effects=[]
    agreement=[]
    for r in rows:
        assert all(r[k]in (0,1)for k in KEYS)
        assert r["holder"]<=r["trace1"] and r["place"]<=r["trace2"]
        groups[r["seed"],r["arm"],r["mask"]].append(r)
    delivered={(int(r["seed"]),r["arm"],int(r["j"])):int(r["exact"])
               for r in load(ROOT/"damask_items_001.csv")if r["panel"]=="novel"}
    assert len(groups)==3*3*32
    for (i,a,n),v in sorted(groups.items()):
        assert [q["j"]for q in v]==list(range(48))
        together=[q["wait"]*q["holder"]*q["place"]for q in v]
        z={k:sum(q[k]for q in v)for k in KEYS}
        whole=sum(all(together[j:j+4])for j in range(0,48,4))
        summary.append(dict(seed=i,arm=a,mask=n,n=48,joint=sum(together),groups=whole,**z))
        if n==31:
            for k,key in enumerate(("wait","holder","place")):
                x=y=lost=gain=0
                for r in v:
                    g=2*r["j"]
                    assert (delivered[i,a,g]^delivered[i,a,g+1])&7==0
                    final=(delivered[i,a,g]>>k)&1
                    x+=r[key]
                    y+=final
                    lost+=int(r[key]>final)
                    gain+=int(r[key]<final)
                agreement.append(dict(seed=i,arm=a,task=key,n=48,mixer=x,delivered=y,added=gain,lost=lost))
    for (i,a),group in itertools.groupby(sorted(groups),key=lambda x:x[:2]):
        assert len(list(group))==32
        def vs(high,low,key):
            x,y=groups[i,a,high],groups[i,a,low]
            return [u[key]-v[key]for v,u in zip(x,y)]
        for j,name in enumerate(u.FACTORS):
            bit=1<<j
            for key in ("holder","place","trace1","known1","known2","speech1","speech2"):
                alone=vs(31,31^bit,key)
                all_cases=[w for n in range(32)if n&bit for w in vs(n,n^bit,key)]
                assert len(all_cases)==768
                effects.append(dict(seed=i,arm=a,factor=name,task=key,n=48,
                          repairs=alone.count(1),spoils=alone.count(-1),net=sum(alone),
                          contrasts=768,marginal_net=sum(all_cases),marginal_points=round(100*sum(all_cases)/768,4)))
    decision=[]
    for f in u.FACTORS:
        vals=[v for v in effects if v["task"]=="holder"and v["arm"]=="residual"and v["factor"]==f]
        assert len(vals)==3
        take=sum(v["net"]>=12 and v["marginal_net"]>0 for v in vals)
        decision.append(dict(factor=f,n=3,support=take,priority=int(take>=2)))
    return dict(summary=summary,effects=effects,agreement=agreement,decision=decision)


def save(data):
    raw={file(k):dump(v)for k,v in data.items()}
    assert sum(map(len,raw.values()))<24*2**20
    for p,b in raw.items():
        if p.exists():assert p.read_bytes().replace(b"\r\n",b"\n")==b
    for p,b in raw.items():
        if not p.exists():
            with p.open("xb")as f:f.write(b)


def test():
    rows=[{k:v if k=="arm"else int(v)for k,v in r.items()}for r in load(file("items"))]
    results=tally(rows)
    assert len(rows)==13824
    for k,v in results.items():assert dump(v)==file(k).read_bytes().replace(b"\r\n",b"\n")
    runs=load(file("runs"))
    source={(r["seed"],r["arm"]):r for r in load(ROOT/"damask_runs_001.csv")}
    assert len(runs)==9 and len({(k["seed"],k["arm"])for k in runs})==9
    for i in (1,2,3):assert u.d.q.old.digest(u.generate(i))==PINS[i-1]
    for r in runs:
        i=int(r["seed"])
        subset=[q for q in rows if q["seed"]==i and q["arm"]==r["arm"]]
        assert r["deck"]==PINS[i-1] and proof(subset)==r["receipt"]
        assert r["source"]==source[str(i),r["arm"]]["proof"]
    print("UNBRAID",len(rows),"matched tests",results["decision"])


if __name__=="__main__":
    assert not sys.flags.optimize
    test()
