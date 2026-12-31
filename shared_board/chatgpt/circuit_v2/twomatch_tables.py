"""Read the available TWOMATCH results and verify all supplied ranks.

Use -I -B -S. Source letters, ranks and the incidence definitions suffice.
No learned model or numerical dependencies. The complete recomputation
of frequencies is provided by twomatch.py.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import factortable_layout as io
import fourcornersr as plan
import twomatch_rank as paths


def block(data,keys):
    return tuple(int(data[k])for k in keys.split())


def source(c,prefix):
    lines=defaultdict(dict)
    check={}
    for r in io.load(prefix+"letters"):
        if r["split"]!="physical" or r["arm"] not in ("left","right"):
            continue
        key=(*block(r,"table seed"),r["arm"])
        j=int(r["stripe"])
        assert j not in lines[key]
        lines[key][j]=r["choices"]
    for r in io.load(prefix+"runs"):
        if r["split"]!="physical" or r["arm"] not in ("left","right"):
            continue
        key=(*block(r,"table seed"),r["arm"])
        assert key not in check and int(r["step"])==8000
        pieces=[lines[key][i] for i in range(len(lines[key]))]
        assert c.signature(pieces)==r["digest"] and r["mask"]==c.principal_masks()["physical"]
        seq="".join(pieces).replace(".","")
        assert len(seq)==115**2 and seq[::116]==r["monitor"].replace(".","")
        assert set(seq)<=set("abcdefghijklmnopqrstuvwx")
        check[key]=tuple(ord(v)-97 for v in seq)
    assert len(check)==len(lines)==18
    return check


def one(c,prefix,names,origin):
    raw=source(c,origin)
    panels={}
    terms=defaultdict(dict)
    proofs={}
    for r in io.load(prefix+"groups"):
        k=(*block(r,"table seed"),r["mode"])
        assert k not in panels
        panels[k]=r
    for r in io.load(prefix+"counts"):
        k=(*block(r,"table seed"),r["mode"],int(r["decay"]),r["split"])
        i=int(r["block"])
        assert i not in terms[k]
        terms[k][i]=r
    for r in io.load(prefix+"witness"):
        k=(*block(r,"table seed"),r["mode"],int(r["block"]))
        assert k not in proofs
        proofs[k]=r
    assert len(panels)==18 and len(terms)==792 and all(len(g)==6 for g in terms.values())
    used=set()
    result=defaultdict(list)
    for name,t in zip(names,c.TABLES,strict=True):
        edges=[p[:2]for p in c.full(t)[300:415]]
        engine=paths.Ranks(23,edges)
        n=engine.total
        denom=3*n*(n-1)
        for j,s in enumerate(c.STARTS,1):
            label=name+str(j)
            signals=[raw[t,s,arm] for arm in ("left","right")]
            intact=[z[::116]for z in signals]
            combined=[]
            both=True
            high=True
            for mode in ("paired","strict"):
                kt=(t,s,mode)
                g=panels[kt]
                ix=(*kt,1,"physical")
                local=terms[ix]
                tot,alt,direct,la,lb,bound,k=block(g,"C other direct rows cols lower positive")
                assert 0<=direct<=tot==la+lb<=denom
                assert int(g["N"])==n
                for field in ("U","D","complete","C","lower","direct","rows","cols"):
                    assert int(g[field])==sum(int(u[field])for u in local.values())
                assert k==sum(int(u["C"])>0 for u in local.values())
                rest=[sum(int(u["C"])for u in v.values())for z,v in terms.items()
                      if z[:3]==kt and z!=ix]
                assert len(rest)==43 and max(rest)==alt and rest.count(alt)==int(g["ties"])
                assert (tot>alt)==bool(int(g["above"]))
                both=both and tot>0 and g["practice"]=="4" and g["unclear"]=="0"
                high=high and tot>alt
                combined.extend([tot,alt,k])
                result["z"+mode].append([label,n,tot,alt,direct,la,lb,bound,k,
                                         f"{100*tot/denom:.6f}"])
                for i,b in enumerate(c.BLOCKS[t]):
                    h=(*kt,i)
                    count=int(local[i]["C"])
                    assert (h in proofs)==bool(count)
                    if not count:
                        continue
                    used.add(h)
                    cert=proofs[h]
                    a,z=block(cert,"first second")
                    test=paths.checker(signals,intact,intact,b[4:],mode=="strict")
                    p,q,r,v=paths.verify(engine,b,a,z,test)
                    codes=["".join(map(str,y))for y in (r,v)]
                    assert codes==[cert["hits1"],cert["hits2"]]
                    assert cert["axis"]==("r" if p[2:]==q[2:] else "c")
                    result["zproof"].append([label,mode,i+1,a,z,*codes,*p,*q,cert["axis"]])
            assert all(int(panels[t,s,m]["met"])==int(both)for m in ("paired","strict"))
            result["zall"].append([label,n,*combined,int(both),int(high and both)])
        engine.count.cache_clear()
    assert used==set(proofs)
    return dict(result)


def build(dev=False):
    values=one(plan.old,"twomatch_first_","GHI","fourcorners_")
    if not dev:
        w=one(plan.design(),"twomatch_fresh_","JKL",plan.PREFIX)
        for k,q in w.items():
            values.setdefault(k,[]).extend(q)
    return values


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("run isolated Python with assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--original-only",action="store_true")
    ap.add_argument("--check",type=Path)
    ap.add_argument("--json",action="store_true")
    args=ap.parse_args()
    result=build(args.original_only)
    if args.check:
        entries=json.loads(args.check.read_bytes())
        assert set(result)=={v["checked"]for v in entries.values()}
        for v in entries.values():
            assert v["data"]==result[v["checked"]]
        print("Verified",len(result),"blocks",file=sys.stderr)
    if args.json:
        print(json.dumps(result,sort_keys=True))
    else:
        for key,v in result.items():
            print(key,len(v))
            for r in v:
                print(*r)
