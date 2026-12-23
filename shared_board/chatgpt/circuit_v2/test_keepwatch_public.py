"""Independent KEEPWATCH public recount. No models or private files."""
import collections
import csv
from pathlib import Path
import math
import sys


def rows(key):
    for p in sorted((Path(__file__).parent/"metrics").glob("keepwatch_"+key+"_*.csv")):
        with p.open(encoding="utf-8-sig",newline="") as f:
            yield from csv.DictReader(f)


def key(z):
    return int(z["seed"]),z["arm"],z["family"]


def check():
    assert not sys.flags.optimize
    setup={int(q["seed"]):q for q in rows("setup")}
    assert setup and set(setup).issubset({1,2,3})
    for s in setup.values():
        assert [int(s[k]) for k in ("dimension","reference","updates","batch","ticks")]==[6,9216,480,32,8]
        assert float(s["lr"])==.006 and float(s["clip"])==1 and float(s["threshold"])==.5
    steps={}
    for r in rows("training"):
        s=int(r["seed"])
        j=int(r["step"])
        assert 0<=int(r["correct"])<=256 and math.isfinite(float(r["loss"])) and math.isfinite(float(r["norm"]))
        k=(s,r["arm"],j)
        val=(r["loss"],r["norm"],r["correct"],r["stream"])
        if k in steps:
            assert 97<=j<=106 and steps[k]==val
        steps[k]=val
    proofs={}
    for r in rows("replay"):
        s,k=int(r["seed"]),r["arm"]
        assert setup[s]["setup"]==r["setup"]
        assert int(r["coefficients"])==dict(rc=249,gru=259,instant=241)[k]
        a,b=int(r["first"]),int(r["last"])
        assert (a,b)==dict(pre=(1,106),fit=(97,480))[r["phase"]]
        assert all((s,k,j)in steps for j in range(a,b+1))
        value=tuple(r[u] for u in ("proof","tail","moments"))
        if a==1:
            assert (s,k)not in proofs
            proofs[s,k]=value
        else:
            assert proofs[s,k]==value
    groups=collections.defaultdict(dict)
    for z in rows("cases"):
        s,k,f=key(z)
        j=int(z["j"])
        assert j not in groups[s,k,f]
        a,b,x=[int(z[q]) for q in ("same","changed","exchange")]
        n=int(z["observed"])
        assert n>=int(z["render"])==int(z["change"])+int(f=="delay")
        assert 0<=n<=8
        bits=lambda m:tuple(bool((m>>t)&1)for t in range(8))
        same,alter,opp=map(bits,(a,b,x))
        assert same[:n]==alter[:n]
        demand=tuple(t<n for t in range(8))
        visible=n<8
        prompt=visible and not alter[n]
        values=dict(stable=all(same),prior=all(alter[:n]),visible=visible,immediate=prompt,
                    entire=visible and alter==demand,obey=visible and alter==demand and all(same),
                    masked=visible and not same[n],swapped=visible and not opp[n],
                    restarted=prompt and any(alter[n+1:]))
        if k in ("leave","lock"):
            assert a==b==x==(255 if k=="leave" else 0)
        assert all(int(z[q])==int(v) for q,v in values.items())
        groups[s,k,f][j]=(values,z["paired"])
    panels=collections.defaultdict(dict)
    for r in rows("panels"):
        s,k,f=key(r)
        d=groups.pop((s,k,f))
        assert len(d)==int(r["n"])==256 and len(set(z[1] for z in d.values()))==256
        assert set(d)==set(range(256)) and setup[s]["setup"]==r["setup"]
        counts={u:sum(z[0][u]for z in d.values())for u in d[0][0]}
        assert all(int(r[u])==v for u,v in counts.items())
        n=counts["visible"]
        assert int(r["hidden"])==256-n
        hard=f in ("stop","motion","face","delay")
        primary=(n>0 and counts["obey"]/n>=.99 and counts["stable"]/256>=.99
                 and (not hard or counts["immediate"]==n))
        evidence=all(counts["immediate"]-counts[u]>=math.ceil(.8*n)for u in ("masked","swapped"))
        assert int(r["primary"])==primary and int(r["evidence"])==evidence
        assert int(r["passed"])==(primary and evidence)
        assert f not in panels[s,k]
        panels[s,k][f]=int(r["passed"]),int(r["replay"])
    assert not groups
    summary={}
    for r in rows("summary"):
        s,k=int(r["seed"]),r["arm"]
        block=panels.pop((s,k))
        assert set(block)=={"stop","other","face","digit","motion","delay","courtesy"}
        assert int(r["panels"])==7 and int(r["success"])==all(t[0] for t in block.values())
        assert int(r["replay"])==all(t[1] for t in block.values())
        assert int(r["qualified"])==all(ok and replay for ok,replay in block.values())
        summary[s,k]=int(r["qualified"])
    print("KEEPWATCH independent",len(steps),"unique fit steps across arms",summary,
          "pending panels",len(panels))


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()
