"""OVERTONES. Fixed diagnostics on verified four-way command leads. No adjustment to the policy."""
from pathlib import Path
from collections import defaultdict
from itertools import product
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dialect_cases import KEYS,manifest,pin
from livery_counts import masks,score,buckets,rows
from report import output

MASKS=("base","command","opening","interaction","order","command_order","opening_order","triple")
LEVELS=("actual","origin","other_openings","other_commands","unrelated","within")
CELLS=tuple(product(range(6),range(24),range(2)))
assert len(CELLS)==288


def decompose(values):
    # For subset S, N times its conditional mean is integral in this balanced design.
    assert set(values)==set(CELLS)
    n=len(CELLS)
    pieces=[]
    norms=[]
    for axis in range(8):
        sums=defaultdict(int)
        pick=[j for j in range(3)if axis>>j&1]
        keys={k:tuple(k[j]for j in pick)for k in CELLS}
        for k,t in keys.items():sums[t]+=values[k]
        part={k:sums[t]*len(sums)-sum(pieces[s][k]for s in range(axis)if (s&axis)==s)
              for k,t in keys.items()}
        pieces.append(part)
        norms.append(sum(v*v for v in part.values()))
    assert all(n*values[k]==sum(p[k]for p in pieces)for k in CELLS)
    assert sum(norms)==sum(v*v for v in values.values())*n*n
    # Values are sums and differences, twice the actual micro-log leads.
    return dict(mean_square=round(sum(norms)/(4*n**3)),
                **{name:round(v*10**6/max(1,sum(norms)))for name,v in zip(MASKS,norms,strict=True)})


def quartets(data):
    centre={};separation={};actual={}
    for p,block in enumerate(data):
        for j,quad in enumerate(zip(*block,strict=True)):
            a,b,c,d=[x[2]for x in quad]
            B=a+b+c+d
            A=a-b+c-d
            P=a+b-c-d
            R=a-b-c+d
            assert [4*k for k in (a,b,c,d)]==[B+P+A+R,B+P-A-R,B-P+A-R,B-P-A+R]
            for o,(x,y)in enumerate((quad[:2],quad[2:])):
                k=(p,j,o)
                centre[k]=x[2]+y[2]
                separation[k]=x[2]-y[2]
                actual[k]=(x[0]==0,y[0]==1)
            assert (A>abs(R))==(a>b and c>d)
            assert (A+R>abs(B+P)and A-R>abs(B-P))==(a>0>b and c>0>d)
    return centre,separation,actual


def separate(c,s,actual):
    choices=defaultdict(dict)
    by_order=defaultdict(int);by_opening=defaultdict(int);by_pair=defaultdict(int)
    for (p,j,o),v in c.items():
        by_order[o]+=v;by_opening[j,o]+=v;by_pair[p,o]+=v
    for k in CELLS:
        p,j,o=k
        u=c[k]
        offsets=((0,1),(by_pair[p,o]-u,23),(by_opening[j,o]-u,5),
                 (by_order[o]-by_opening[j,o]-by_pair[p,o]+u,115),(u,1))
        choices["actual"][k]=actual[k]
        for mode,(t,n)in zip(LEVELS[1:],offsets,strict=True):
            # Equality fails both strict comparisons, independent of the model's tie policy.
            choices[mode][k]=((u+s[k])*n>t,(u-s[k])*n<t)
    out=[]
    for label in LEVELS:
        r=choices[label]
        matched=[all(all(r[p,j,o])for o in (0,1))for p in range(6)for j in range(24)]
        if label=="actual":real=matched
        if label=="origin":baseline=matched
        left=real if label=="actual"else baseline
        n=sum(matched)
        good=sum(not u and v for u,v in zip(left,matched,strict=True))
        bad=sum(u and not v for u,v in zip(left,matched,strict=True))
        assert n==sum(left)+good-bad
        out.append(dict(method=label,groups=n,repairs=good,spoils=bad,go_loss=sum(not t[0]for t in r.values()),
                        quiet_loss=sum(not t[1]for t in r.values())))
    return out


def digest(g):
    data=[];outside=zeros=0
    for j,row in enumerate(g):
        assert row["pair"]==j
        q=[[[row[f"{a}_{v}_{x}"]for x in range(3)]for v in range(24)]for a in range(4)]
        assert pin(q)==row["readout"]and all(row[k]==v for k,v in masks(q).items())
        outside+=sum(v[0]>=2 for a in q for v in a)
        zeros+=sum(v[2]==0 for a in q for v in a)
        data.append(q)
    c,s,d=quartets(data)
    actual,*t=separate(c,s,d)
    u=score(g)
    assert actual["groups"]==u["specific"] and t[-1]["groups"]==u["both"]
    return dict(other=outside,tie=zeros,backwards=u["backwards"],rank=u["both"],exact=u["specific"]),c,s,[actual,*t]


def recount(raw):
    detail=[];summary=[];swaps=[]
    reference={}
    expected=manifest()
    for (study,i),v in buckets(raw,"study","seed").items():
        public=[r for r in rows("phrases",study)if r["seed"]==i]
        run,=[q for q in rows("runs",study)if q["seed"]==i]
        assert pin(public)==run["phrases"]
        assert len(public)==len(v)
        for x,y in zip(public,v,strict=True):
            assert all(y[k]==v0 for k,v0 in x.items())
        for (arm,),group in buckets(v,"arm").items():
            assert [r["messages"]for r in group]==expected
            assert [(r["frame"],r["separator"],r["pair"])for r in group]==list(KEYS)
            signature=pin([(r["messages"],r["signals"],r["readout"])for r in group])
            if study in ("barline","seesaw","lectern")and arm in ("middle","sweep"):
                assert reference[i,arm]==signature
                continue
            if study=="lectern"and arm=="middlefree":
                assert reference[i,"middlecov"]==signature
                continue
            assert (i,arm)not in reference
            reference[i,arm]=signature
            for (f,sep),g in buckets(group,"frame","separator").items():
                tag=dict(seed=i,arm=arm,frame=f,separator=sep)
                stats,c,s,t=digest(g)
                for label,x in zip(("midpoint","contrast"),(c,s),strict=True):
                    detail.append(dict(**tag,signal=label,**decompose(x)))
                summary.append(dict(**tag,**stats,**{v["method"]:v["groups"]for v in t[1:]}))
                swaps.extend(dict(**tag,**v)for v in t)
    return dict(components=detail,summary=summary,contrasts=swaps)


def collect(h):
    assert h.is_dir()and h==h.resolve()
    raw=[]
    for run in rows("runs","vocative"):
        i=run["seed"]
        d=h/"v2vocative29"/str(i)
        assert d==d.resolve()
        x,y=[json.loads((d/(k+".json")).read_text())for k in ("exam","repeat")]
        assert x["proof"]==y["proof"]and pin(x["proof"])==x["stamp"]==y["stamp"]==run["proof"]
        entries={}
        for n,(f,sep,p)in enumerate(KEYS,12):
            a,b=[json.loads((d/f"{part}_t{n}.json").read_text())for part in ("exam","repeat")]
            assert a["index"]==b["index"]==n and a["data"]==b["data"]
            z=a["data"]
            assert a["stamp"]==b["stamp"]==pin(z)==x["proof"]["parts"][n]
            for name,t in z["outputs"].items():
                arm,end=name.split("_")
                assert end=="4096"
                entries[arm,f,sep,p]=(t,pin(z["signals"]),z["lines"])
        for r in rows("phrases","vocative"):
            if r["seed"]!=i:continue
            values,sig,msg=entries.pop((r["arm"],r["frame"],r["separator"],r["pair"]))
            assert sig==r["signals"]and msg==r["messages"]and pin(values)==r["readout"]
            raw.append(dict(study="vocative",**r,**{f"{j}_{k}_{l}":value for j,group in enumerate(values)
                       for k,row in enumerate(group)for l,value in enumerate(row)}))
        assert not entries
    assert raw
    return raw


def material(records):
    return records+[dict(study=key,**r)for key in ("barline","seesaw","lectern")
                    for r in rows("phrases",key)]


def report(h):
    if h:
        raw=collect(h)
        for n in range(0,len(raw),132):output(f"overtones_margins_{1+n//132:03d}.csv",raw[n:n+132])
        assert raw==list(rows("margins","overtones"))
    contents=material(list(rows("margins","overtones")))
    assert contents
    for key,body in recount(contents).items():
        if h:
            for n in range(0,len(body),528):output(f"overtones_{key}_{1+n//528:03d}.csv",body[n:n+528])
        assert body==list(rows(key,"overtones")),key
    print("OVERTONES",len(contents),"source blocks, including matched controls")


def test():
    assert decompose({k:0 for k in CELLS})["mean_square"]==0
    for idx,name in enumerate(MASKS):
        v={k:(-1)**sum(y for j,y in enumerate(k)if idx>>j&1)for k in CELLS}
        assert decompose(v)[name]==1000000
    for dim,winner in ((0,"other_openings"),(1,"other_commands")):
        mid={k:20*(-1)**k[dim]for k in CELLS}
        good={k:2 for k in CELLS}
        raw={k:(t>0,t<0)for k,t in mid.items()}
        x={r["method"]:r for r in separate(mid,good,raw)}
        assert x[winner]["groups"]==144 and x["origin"]["groups"]==0
        assert x["unrelated"]["groups"]==0
        good[1,2,0]=0
        assert separate(mid,good,raw)[-1]["groups"]==143
        assert separate(mid,good,raw)[-1]["quiet_loss"]==1
    print("OVERTONES eight orthogonal patterns, strict ties and transferred offsets checked")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==2
    if sys.argv[1]=="test":test()
    else:report(None if sys.argv[1]=="verify"else Path(sys.argv[1]))
