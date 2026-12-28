"""LIVERY. Full cross, public 24-bit per-world masks and stratified counts."""
from pathlib import Path
from itertools import product
from functools import lru_cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pennon_counts import case,pin,rows,AXES,STYLES,play,buckets,trial

ARMS=("global","close","shift","level")
WHOLE=(1<<24)-1
SLOTS=("time","speaker","choice","comma")
ALL=tuple(product(SLOTS,range(10),range(18)))
FIELDS=tuple(f"{label}_{x}"for label in AXES for x in ("quiet","reply","other","tied"))
PAIRS=("specific","first","last","both","backwards","eligible","wrong","valid","blocked","open")
assert len(ALL)==720


@lru_cache(maxsize=1)
def base():return play("direct")


def group(f,a,b):
    name=f if f!="comma"else"choice"
    verbs=(case.PAIRS+case.UNSEEN)[b]
    frame=(case.FORMS[name]+case.HELD[name])[a]
    bank=[]
    for scene in base():
        strings=[case.line(scene["ask"],frame,verbs,p,q)for p in (0,1)for q in (0,1)]
        if f=="comma":
            assert all(t.count('." ' )>=1 for t in strings)
            # Replace only the first newly added period, even with quoted text in the base.
            k=len(scene["ask"])
            strings=[s[:k]+s[k:].replace('." ','," ',1)for s in strings]
        assert len(set(strings))==4
        assert len({tuple(sorted(case.WORD.findall(t.lower())))for t in strings})==1
        bank.append(strings)
    assert len({v for line in bank for v in line})==96
    return bank


def pack(mask):return sum(1<<j for j,t in enumerate(mask)if t)


def masks(data):
    assert len(data)==4 and all(len(v)==24 for v in data)
    entry={}
    for key,block in zip(AXES,data,strict=True):
        assert all(z[0]in (0,1,2,3)and len(z)==3 for z in block)
        entry[key+"_quiet"]=pack(z[0]==1 for z in block)
        entry[key+"_reply"]=pack(z[0]==0 for z in block)
        entry[key+"_other"]=pack(z[0]>=2 for z in block)
        entry[key+"_tied"]=pack(z[1]==0 for z in block)
    x,y,z,w=([t[2]for t in g]for g in data)
    high=lambda a,b:pack(c>d for c,d in zip(a,b,strict=True))
    entry["last"]=high(x,y)
    entry["first"]=high(z,w)
    entry["backwards"]=high(y,x)&high(w,z)
    entry["eligible"]=high(x,y)&high(z,w)&high(x,w)&high(z,y)
    return entry


def decoded(row):
    assert all(0<=row[k]<=WHOLE for k in FIELDS+("first","last","backwards","eligible"))
    for a in AXES:
        u,v,q=[row[a+"_"+k]for k in ("quiet","reply","other")]
        assert not u&v and not q&(u|v)and u|v|q==WHOLE
    r={k:row[k]for k in ("first","last","backwards","eligible")}
    r["both"]=r["first"]&r["last"]
    assert not ((r["first"]|r["last"])&r["backwards"])
    assert not r["eligible"]&~r["both"]
    r["valid"]=row["first_go_reply"]&row["last_go_reply"]
    r["blocked"]=row["first_wait_quiet"]&row["last_wait_quiet"]
    r["specific"]=r["valid"]&r["blocked"]
    r["wrong"]=row["first_go_other"]|row["first_wait_other"]|row["last_go_other"]|row["last_wait_other"]
    r["open"]=row["first_wait_reply"]|row["last_wait_reply"]
    r["false_refusal"]=row["first_go_quiet"].bit_count()+row["last_go_quiet"].bit_count()
    r["failed_stop"]=48-row["first_wait_quiet"].bit_count()-row["last_wait_quiet"].bit_count()
    r["ties"]=sum(row[k+"_tied"].bit_count()for k in AXES)
    return r


def score(rows0):
    results=[decoded(x)for x in rows0]
    return dict(n=len(results)*24,**{k:sum(r[k].bit_count()for r in results)for k in PAIRS},
          **{k:sum(r[k]for r in results)for k in ("false_refusal","failed_stop","ties")})


def anchors(points):
    for (scenario,family,j),ref in points.items():
        if scenario=="practice":continue
        a=8+(j//6)%2 if scenario in ("roles","held")else j%8
        b=12+j%6 if scenario in ("verbs","held")else j%12
        yield (family,a,b,j),ref


def comparison(ref,alt):
    a,b=decoded(ref),decoded(alt)
    return {k+"_"+direction:(left[k]&~right[k]).bit_count()for k in ("both","specific","blocked","valid")
          for direction,left,right in (("repair",b,a),("loss",a,b))}


def total(runs,items):
    assert runs and len({g["seed"]for g in runs})==len(runs)
    assert len(items)==len(runs)*len(ARMS)*len(ALL)
    checks=buckets(items,"seed","arm")
    earlier=buckets(rows("commands","truss"),"seed","arm")
    events=[];effects=[];table=[];gates=[];panels=[]
    hashes={(r["seed"]):r["exam"]for r in rows("runs","truss")}
    for run in runs:
        i=run["seed"]
        assert run["exam"]==hashes[i]and run["items"]==pin([r for r in items if r["seed"]==i])
        assert run["anchors"]==len(ARMS)*288 and run["messages"]==69120
        for m in ARMS:
            id0=dict(seed=i,arm=m)
            block=checks[i,m]
            index={(r["family"],r["frame"],r["verb"]):r for r in block}
            assert tuple(index)==ALL and len(block)==len(ALL)
            observed={(r["scenario"],r["family"],r["j"]):r for r in earlier[i,m]}
            record={}
            for (family,a,b,j),old in anchors(observed):
                z=decoded(index[family,a,b])
                old_score=trial(old)
                for k in ("specific","both","eligible","backwards"):
                    assert (z[k]>>j)&1==old_score[k]
                if family=="choice"and a>=8:
                    record.setdefault((a,b>=12),[]).append(old_score)
            assert set(record)==set(product((8,9),(0,1)))
            for (a,b),part in record.items():
                assert len(part)==12
                events.append(dict(**id0,frame=a,fresh=int(b),n=12,
                   **{k:sum(x[k]for x in part)for k in ("specific","both","backwards")}))
            for a,b in product(range(10),range(18)):
                effects.append(dict(**id0,frame=a,verb=b,**comparison(index["choice",a,b],index["comma",a,b])))
            deficits=[]
            for f in SLOTS:
                for flag in (0,1):
                    verbs=range(12,18)if flag else range(12)
                    t={}
                    for a in range(12):
                        frames=[a]if a<10 else range(8)if a==10 else range(8,10)
                        summary=score([index[f,r,v]for r in frames for v in verbs])
                        t[a]=summary
                        table.append(dict(**id0,family=f,frame=a,fresh=flag,**summary))
                    if f=="choice":
                        def loss(a,key):
                            n,k=t[10]["n"],t[a]["n"]
                            return int(5*(t[10][key]*k-t[a][key]*n)>=n*k)
                        deficits.extend([loss(a,"specific")for a in (8,9)]+[loss(11,"both")])
                for k,span in enumerate((range(8),range(8,10))):
                    for v in range(18):
                        panels.append(dict(**id0,family=f,held=k,verb=v,**score([index[f,a,v]for a in span])))
            assert len(deficits)==6
            gates.append(dict(**id0,individual=sum(deficits),n=6,gap=int(all(deficits))))
    return dict(summary=table,earlier=events,panels=panels,comma=effects,gates=gates)


def verify():
    data=total(list(rows("runs","livery")),list(rows("items","livery")))
    for k,v in data.items():assert list(rows(k,"livery"))==v
    for v in data["gates"]:print("LIVERY",*v.values())


if __name__=="__main__":
    assert not sys.flags.optimize
    if sys.argv[1:]==["check"]:
        values={k:pin(group(*k))for k in ALL}
        assert len(set(values.values()))==720
        print(pin(list(values.values())))
    else:verify()
